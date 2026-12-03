import json
import math
import re
import uuid
from datetime import datetime
from fastapi import FastAPI, HTTPException
from minio.error import S3Error
from clients.storage import StorageClient
from clients.model import ModelClient
from schemas.common import (
    XAIResponse,
    UC1SaliencyRequest, UC1PrototypeRequest,
    UC2OcclusionRequest, UC2LIMERequest,
    UC3UERequest, UC3InstanceRequest, UC3GlobalRequest,
)
from xai.uc1_vision.saliency import run_saliency
from xai.uc2_nlp.occlusion import load_text_from_csv, run_occlusion
from xai.uc2_nlp.lime import run_lime
from xai.uc3_telecom import (
    loader as uc3_loader, ue as uc3_ue, instance as uc3_instance,
    text as uc3_text, plots as uc3_plots,
)
import config

app = FastAPI(title="xai-api")


# RustFS unreachable (timeouts / refused): answer 503 with a clear message instead
# of a bare 500, so the dashboard can tell the user what is wrong.
import urllib3  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402


@app.exception_handler(urllib3.exceptions.HTTPError)
async def _storage_unreachable(_request: Request, exc: Exception):
    return JSONResponse(
        status_code=503,
        content={"detail": f"RustFS storage unreachable ({type(exc).__name__}); try again later"},
    )

storage = StorageClient()
model = ModelClient()

def make_result_key(prefix: str, method: str, user_id: str = "default",
                    sample_index: int = None, detection_index: int = None,
                    target_class: str = None, ext: str = "json") -> str:
    """Build a human-readable result filename."""
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:8]

    parts = [user_id, method]
    if detection_index is not None:
        parts.append(f"det{detection_index}")
    if sample_index is not None:
        parts.append(f"sample{sample_index}")
    if target_class:
        parts.append(target_class.lower().replace(" ", "_"))
    parts.append(ts)
    parts.append(short_id)

    filename = "_".join(parts) + f".{ext}"
    return f"{prefix}/{filename}"


@app.on_event("startup")
def ensure_buckets():
    """Create buckets if they don't exist (needed for fresh RustFS)."""
    for bucket in [config.UC1_BUCKET, config.UC2_BUCKET, config.UC3_BUCKET]:
        try:
            if not storage._client.bucket_exists(bucket):
                storage._client.make_bucket(bucket)
                print(f"Created bucket: {bucket}")
        except Exception as e:
            print(f"Warning: could not ensure bucket {bucket}: {e}")


def parse_minio_ref(ref: str) -> tuple[str, str]:
    """Parse 'minio://bucket/path/to/object' -> (bucket, object_name)."""
    without_scheme = ref.removeprefix("minio://")
    bucket, _, object_name = without_scheme.partition("/")
    return bucket, object_name


# --- Health ---

@app.get("/health")
def health():
    return {"status": "ok"}


# --- UC1: Vision ---

@app.post("/uc1/saliency", response_model=XAIResponse)
def uc1_saliency(req: UC1SaliencyRequest):
    import base64

    # 1. Load image from MinIO
    bucket, object_name = parse_minio_ref(req.image_ref)
    image_bytes = storage.get_object_bytes(bucket, object_name)

    # 2. Run saliency
    heatmap_png, detection_info = run_saliency(
        image_bytes,
        detection_index=req.detection_index,
        model_predict=model.predict_uc1,
        patch_size=req.patch_size,
        stride=req.stride,
        iou_thres=req.iou_thres,
    )

    if heatmap_png is None:
        raise HTTPException(status_code=422, detail="No detections found in image")

    # 3. Store full result to MinIO
    result_key = make_result_key(
        prefix=f"{config.RESULTS_PREFIX}/uc1/saliency",
        method="saliency",
        user_id=req.user_id,
        detection_index=req.detection_index,
        ext="png",
    )
    storage.put_object_bytes(config.UC1_BUCKET, result_key, heatmap_png, content_type="image/png")

    # 4. Return heatmap as base64 + storage ref
    return XAIResponse(
        result=base64.b64encode(heatmap_png).decode(),
        storage_ref=storage.ref(config.UC1_BUCKET, result_key),
    )


@app.post("/uc1/prototypes", response_model=XAIResponse)
def uc1_prototypes(req: UC1PrototypeRequest):
    raise HTTPException(status_code=501, detail="Not implemented yet")


# --- UC2: NLP ---

@app.post("/uc2/occlusion", response_model=XAIResponse)
def uc2_occlusion(req: UC2OcclusionRequest):
    if req.text is not None:
        text = req.text
        true_sentiment = req.true_sentiment or ""
    else:
        if not req.text_ref:
            raise HTTPException(status_code=400, detail="Provide `text` or `text_ref` + sample_index")
        bucket, object_name = parse_minio_ref(req.text_ref)
        csv_bytes = storage.get_object_bytes(bucket, object_name)
        text, true_sentiment = load_text_from_csv(csv_bytes, req.sample_index)

    # 2. Run occlusion (model_predict is the ModelClient call)
    result = run_occlusion(text, model_predict=model.predict_uc2)

    # 3. Store full result to MinIO
    result_key = make_result_key(
        prefix=f"{config.RESULTS_PREFIX}/uc2/occlusion",
        method="occlusion",
        user_id=req.user_id,
        sample_index=req.sample_index,
        target_class=result.get("target_class", ""),
        ext="json",
    )
    full_result = {"text": text, "true_sentiment": true_sentiment, **result}
    storage.put_object_bytes(
        config.UC2_BUCKET, result_key,
        json.dumps(full_result).encode(),
        content_type="application/json",
    )

    # 4. Return all word scores + storage ref
    return XAIResponse(
        result={
            "target_class": result["target_class"],
            "baseline_score": result["baseline_score"],
            "word_scores": result["word_scores"],  # all words, sorted by |importance|
        },
        storage_ref=storage.ref(config.UC2_BUCKET, result_key),
    )


@app.post("/uc2/lime", response_model=XAIResponse)
def uc2_lime(req: UC2LIMERequest):
    if req.text is not None:
        text = req.text
        true_sentiment = req.true_sentiment or ""
    else:
        if not req.text_ref:
            raise HTTPException(status_code=400, detail="Provide `text` or `text_ref` + sample_index")
        bucket, object_name = parse_minio_ref(req.text_ref)
        csv_bytes = storage.get_object_bytes(bucket, object_name)
        text, true_sentiment = load_text_from_csv(csv_bytes, req.sample_index)

    # 2. Run LIME
    result = run_lime(
        text,
        model_predict=model.predict_uc2,
        num_features=req.num_features,
        num_samples=req.num_samples,
    )

    # 3. Store full result to MinIO
    result_key = make_result_key(
        prefix=f"{config.RESULTS_PREFIX}/uc2/lime",
        method="lime",
        user_id=req.user_id,
        sample_index=req.sample_index,
        target_class=result.get("target_class", ""),
        ext="json",
    )
    full_result = {"text": text, "true_sentiment": true_sentiment, **result}
    storage.put_object_bytes(
        config.UC2_BUCKET, result_key,
        json.dumps(full_result).encode(),
        content_type="application/json",
    )

    # 4. Return all word scores + storage ref
    return XAIResponse(
        result={
            "target_class": result["target_class"],
            "word_scores": result["word_scores"],  # top num_features words from LIME
        },
        storage_ref=storage.ref(config.UC2_BUCKET, result_key),
    )


# --- UC3: Telecom ---
#
# Explains a solved Edge User Assignment instance: reads instance inputs +
# gurobi_solution.csv from MinIO/RustFS; no model API call.

def _jsonable(obj):
    """Make a UC3 result JSON-safe: sets become sorted lists, inf/nan become None."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _natural_key(name: str) -> list:
    """Sort key that orders i_2 before i_10."""
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def _uc3_load_instance(instance_ref: str) -> dict:
    """Load one solved instance from 'minio://bucket/.../<dataset>/<instance>'."""
    bucket, prefix = parse_minio_ref(instance_ref)
    prefix = prefix.rstrip("/")
    dataset_prefix, _, instance = prefix.rpartition("/")
    dataset = dataset_prefix.rpartition("/")[2]
    try:
        files = [storage.get_object_bytes(bucket, f"{prefix}/{name}")
                 for name in uc3_loader.INSTANCE_FILES]
    except S3Error as e:
        raise HTTPException(status_code=404, detail=f"Instance not found at {instance_ref} ({e.code})")
    return uc3_loader.load_instance(*files, dataset, instance)


def _uc3_store_json(result_key: str, full_result: dict):
    storage.put_object_bytes(
        config.UC3_BUCKET, result_key,
        json.dumps(full_result).encode(),
        content_type="application/json",
    )


def _uc3_store_png(result_key: str, png: bytes) -> str:
    storage.put_object_bytes(config.UC3_BUCKET, result_key, png, content_type="image/png")
    return storage.ref(config.UC3_BUCKET, result_key)


@app.get("/uc3/datasets")
def uc3_list_datasets():
    """List dataset folders under datasets/ in the UC3 bucket."""
    try:
        datasets = storage.list_folders(config.UC3_BUCKET, "datasets/")
        return {"bucket": config.UC3_BUCKET, "datasets": datasets}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list UC3 datasets: {e}")


@app.get("/uc3/datasets/{dataset}/instances")
def uc3_list_dataset_instances(dataset: str):
    """List instance folders under datasets/<dataset>/."""
    try:
        instances = storage.list_folders(config.UC3_BUCKET, f"datasets/{dataset}/")
        return {"bucket": config.UC3_BUCKET, "dataset": dataset, "instances": instances}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list UC3 instances: {e}")


@app.post("/uc3/ue", response_model=XAIResponse)
def uc3_explain_ue(req: UC3UERequest):
    data = _uc3_load_instance(req.instance_ref)
    if req.ue_id not in data["user_by_id"]:
        raise HTTPException(status_code=404, detail=f"UE {req.ue_id} not found in {req.instance_ref}")

    result = {"dataset": data["dataset"], "instance": data["instance"], "ue_id": req.ue_id}
    if uc3_ue.is_served(data, req.ue_id):
        assignment = uc3_ue.explain_ue_assignment(data, req.ue_id)
        fragility = uc3_ue.explain_ue_fragility(data, req.ue_id)
        result.update(
            served=True,
            assignment=assignment,
            fragility=fragility,
            text={
                "assignment": uc3_text.format_ue_assignment(assignment),
                "fragility": uc3_text.format_ue_fragility(fragility),
            },
        )
    else:
        rejection = uc3_ue.explain_ue_rejection(data, req.ue_id)
        result.update(
            served=False,
            rejection=rejection,
            text={"rejection": uc3_text.format_ue_rejection(rejection)},
        )
    result = _jsonable(result)

    result_key = f"{config.RESULTS_PREFIX}/uc3/ue/{uuid.uuid4()}.json"
    _uc3_store_json(result_key, {"instance_ref": req.instance_ref, **result})
    return XAIResponse(result=result, storage_ref=storage.ref(config.UC3_BUCKET, result_key))


@app.post("/uc3/instance", response_model=XAIResponse)
def uc3_explain_instance(req: UC3InstanceRequest):
    data = _uc3_load_instance(req.instance_ref)
    dataset, instance = data["dataset"], data["instance"]

    summary = uc3_instance.summarise_instance(data)
    nearest = uc3_instance.nearest_stat(data)
    greedy = uc3_instance.greedy_stat(data)
    greedy_assign = greedy.pop("greedy_assign")

    result_base = f"{config.RESULTS_PREFIX}/uc3/instance/{uuid.uuid4()}"
    result = _jsonable({
        "dataset": dataset,
        "instance": instance,
        "overview": uc3_instance.overview(data),
        "summary": summary,
        "nearest_stat": nearest,
        "greedy_stat": greedy,
        "text": {
            "summary": uc3_text.format_summary(summary),
            "nearest_stat": uc3_text.format_nearest_stat(nearest, dataset, instance),
            "greedy_stat": uc3_text.format_greedy_stat(greedy, dataset, instance),
        },
        "plots": {
            "input": _uc3_store_png(f"{result_base}_input.png", uc3_plots.plot_input(data)),
            "solution": _uc3_store_png(f"{result_base}_solution.png", uc3_plots.plot_solution(data)),
        },
    })
    _uc3_store_json(f"{result_base}.json", {
        "instance_ref": req.instance_ref, **result,
        "greedy_assignments": greedy_assign,
    })
    return XAIResponse(result=result, storage_ref=storage.ref(config.UC3_BUCKET, f"{result_base}.json"))


@app.post("/uc3/global", response_model=XAIResponse)
def uc3_explain_dataset(req: UC3GlobalRequest):
    bucket, prefix = parse_minio_ref(req.dataset_ref)
    prefix = prefix.rstrip("/")
    dataset = prefix.rpartition("/")[2]

    files_by_instance = {}
    for name in storage.list_object_names(bucket, f"{prefix}/"):
        instance, _, file_name = name[len(prefix) + 1:].partition("/")
        files_by_instance.setdefault(instance, set()).add(file_name)
    solved = sorted(
        (inst for inst, files in files_by_instance.items() if files.issuperset(uc3_loader.INSTANCE_FILES)),
        key=_natural_key,
    )
    if not solved:
        raise HTTPException(status_code=404, detail=f"No solved instances found at {req.dataset_ref}")

    instances = [_uc3_load_instance(f"minio://{bucket}/{prefix}/{inst}") for inst in solved]

    nearest_rows = uc3_instance.global_nearest_stat(instances)
    greedy_rows = uc3_instance.global_greedy_stat(instances)

    result_base = f"{config.RESULTS_PREFIX}/uc3/global/{uuid.uuid4()}"
    result = _jsonable({
        "dataset": dataset,
        "n_instances": len(instances),
        "nearest_stat": {
            "rows": nearest_rows,
            "average": uc3_instance.column_means(nearest_rows, uc3_instance.NEAREST_COLUMNS),
        },
        "greedy_stat": {
            "rows": greedy_rows,
            "average": uc3_instance.column_means(greedy_rows, uc3_instance.GREEDY_COLUMNS),
        },
        "text": {
            "nearest_stat": uc3_text.format_global_nearest_stat(nearest_rows, dataset),
            "greedy_stat": uc3_text.format_global_greedy_stat(greedy_rows, dataset),
        },
        "plots": {
            "nearest_stat": _uc3_store_png(f"{result_base}_nearest_stat.png",
                                           uc3_plots.plot_global_nearest_stat(nearest_rows, dataset)),
            "greedy_stat": _uc3_store_png(f"{result_base}_greedy_stat.png",
                                          uc3_plots.plot_global_greedy_stat(greedy_rows, dataset)),
        },
    })
    _uc3_store_json(f"{result_base}.json", {"dataset_ref": req.dataset_ref, **result})
    return XAIResponse(result=result, storage_ref=storage.ref(config.UC3_BUCKET, f"{result_base}.json"))


@app.post("/uc3/sensitivity")
def uc3_sensitivity():
    raise HTTPException(status_code=501, detail="UC3 sensitivity not implemented yet: no solver API")

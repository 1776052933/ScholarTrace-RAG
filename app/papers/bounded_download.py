"""A cancellable wall-clock budget for one PDF, including all fallback engines."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


def download_one(payload, *, output_dir, engine, timeout, cancelled, budget=90):
    deadline = monotonic() + budget
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".pending-") as folder:
        staging = Path(folder)
        request = staging / "request.json"
        request.write_text(json.dumps(dict(title=payload, output_dir=folder, engine=engine,
                                           timeout=min(timeout, 15), rename=True)), encoding="utf8")
        if cancelled.is_set():
            return dict(success=False, error="下载已取消")
        # requests' read timeout cannot bound a slow stream, DNS or multiple fallbacks.
        # A Celery prefork child may not create multiprocessing.Process instances.
        proc = subprocess.Popen([sys.executable, "-m", "app.papers.bounded_download", folder],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return dict(success=False, error=f"单篇下载超过 {budget} 秒，可重试或补传 PDF")
                if cancelled.wait(min(0.2, remaining)):
                    return dict(success=False, error="下载已取消")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if proc.returncode:
            return dict(success=False, error="下载服务异常退出，请重试或补传 PDF")
        result = json.loads((staging / "result.json").read_text(encoding="utf8"))
        if not result.get("success"):
            reason = str(result.get("error", "")).lower()
            tls = any(word in reason for word in ("ssl", "certificate", "tls"))
            message = "来源证书校验失败" if tls else "未找到可用的开放全文"
            if "title does not match" in reason:
                message = "下载的 PDF 标题与所选论文不符"
            return dict(success=False, error=message + "，可重试或补传 PDF")
        pdf = Path(result["file_path"]).resolve()
        if not pdf.is_relative_to(staging) or pdf.suffix.lower() != ".pdf" or not pdf.is_file():
            return dict(success=False, error="未获得有效 PDF")
        destination = root / (sha256(payload["paper_id"].encode()).hexdigest() + ".pdf")
        pdf.replace(destination)
        return dict(success=True, file_path=str(destination), engine_used=result.get("engine_used"))


if __name__ == "__main__":
    from paper_downloader import download_pdf

    directory = Path(sys.argv[1])
    args = json.loads((directory / "request.json").read_text(encoding="utf8"))
    (directory / "result.json").write_text(json.dumps(download_pdf(**args)), encoding="utf8")

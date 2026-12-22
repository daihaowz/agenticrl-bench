"""Run public training jobs on one GPU using a lane-specific mounted queue."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent

def read_request_file(directory, name, maximum):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    stream = os.fdopen(fd, "rb")
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_size > maximum or info.st_nlink != 1:
        stream.close()
        raise ValueError("Invalid request file")
    return stream


def run_job(job_id, directory, expected, private):
    with read_request_file(directory, "config.json", 8192) as stream:
        config = json.load(stream)
    count = config.get('microbatches')
    length = config.get('tokens_per_microbatch')
    if type(count) is not int or count not in (1, 16) or type(length) is not int or length != expected['tokens_per_microbatch'] or config != dict(expected, microbatches=count, tokens_per_microbatch=length):
        return {'exit': 2, 'metrics': {'error': 'Unsupported reproduction configuration.'}, 'diagnostics': []}
    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        wd.chmod(0o755)
        src = wd/'source'
        src.mkdir()
        with read_request_file(directory, "source.tar", 128 * 2**20) as stream, tarfile.open(fileobj=stream, mode="r:") as archive:
            for member in archive:
                path = Path(member.name)
                if not member.isfile() or not path.parts or path.parts[0] != 'areal' or '..' in path.parts:
                    raise ValueError('Invalid source archive member')
                target = src/path
                target.parent.mkdir(exist_ok=True, parents=True)
                with target.open('xb') as f:
                    shutil.copyfileobj(archive.extractfile(member), f)
                target.chmod(0o644)
        (wd/'config.json').write_text(json.dumps(config))
        shutil.copyfile(HERE/'workload.py',wd/'job.py')
        out = wd/'out'
        out.mkdir()
        os.chown(out,65534,65534)
        allowed = ('PATH','LD_LIBRARY_PATH','CUDA_HOME','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','NVIDIA_DRIVER_CAPABILITIES','ACTOR_MODEL','LANG')
        env = {key:os.environ[key] for key in allowed if key in os.environ}
        env.update(PYTHONPATH=str(src),HOME=str(out),TMPDIR=str(out),OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        log = private/(job_id+'.log')
        with log.open('w') as f:
            result = subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=1',str(wd/'job.py'),str(wd/'config.json'),str(out)],cwd=out,env=env,user=65534,group=65534,extra_groups=[],stdout=f,stderr=subprocess.STDOUT,timeout=600)
        lines = log.read_text(errors='replace').splitlines()
        diagnostics = [l[:1000] for l in lines if l.startswith('TRAIN_DIAG')][:200]
        if result.returncode:
            errors=[l[:600] for l in lines if re.search(r'(?:Error|Exception): ',l) and 'ChildFailedError' not in l]
            return {'exit':1,'metrics':{'error':errors[:3] or ['Training failed.']},'diagnostics':diagnostics}
        metrics=json.loads((out/'metrics.json').read_text())
        return {'exit':0,'metrics':metrics,'diagnostics':diagnostics}

def main():
    p=argparse.ArgumentParser()
    for key in ('queue','config','private'):
        p.add_argument(key,type=Path)
    p.add_argument('--stop-file',type=Path)
    a=p.parse_args()
    expected=json.loads(a.config.read_text())
    a.queue.mkdir(parents=True,exist_ok=True)
    a.private.mkdir(parents=True,exist_ok=True)
    ready=a.queue/'ready'
    ready.touch()
    try:
        while not (a.stop_file and a.stop_file.exists()):
            for marker in sorted(a.queue.glob('*/submitted')):
                job=marker.parent
                if not re.fullmatch('[0-9a-f]{32}',job.name) or (job/'result.json').exists(): continue
                try:
                    directory = os.open(job, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                except OSError:
                    continue
                try:
                    try:
                        result = run_job(job.name, directory, expected, a.private)
                    except Exception as exc:
                        (a.private / (job.name + '.error')).write_text(repr(exc))
                        result = {'exit': 1, 'metrics': {'error': 'Training job could not complete.'}, 'diagnostics': []}
                    tmp_name = '.result-' + os.urandom(12).hex()
                    fd = os.open(tmp_name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644, dir_fd=directory)
                    with os.fdopen(fd, 'w') as stream:
                        json.dump(result, stream)
                    os.replace(tmp_name, 'result.json', src_dir_fd=directory, dst_dir_fd=directory)
                finally:
                    os.close(directory)
            time.sleep(1)
    finally:
        ready.unlink(missing_ok=True)

if __name__=='__main__':
    main()

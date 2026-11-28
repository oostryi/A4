"""Cross-process GPU serialization for training and candidate checks."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time


@contextmanager
def gpu_lease(label):
    root=Path(__file__).resolve().parent/'artifacts';root.mkdir(exist_ok=True)
    path=root/'gpu.lock';stream=path.open('a+b')
    stream.seek(0,2)
    if stream.tell()==0: stream.write(b'0');stream.flush()
    while True:
        try:
            stream.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except (OSError,BlockingIOError): time.sleep(2)
    owner=root/'gpu_owner.json'
    owner.write_text(json.dumps(dict(pid=os.getpid(),label=label,started=time.time())),encoding='utf-8')
    try: yield
    finally:
        owner.write_text(json.dumps(dict(pid=None,label='idle')),encoding='utf-8')
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
        stream.close()

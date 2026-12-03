"""Per-record support publication with bounded verification and rollback."""
import hashlib
from pathlib import Path


class PublicationError(RuntimeError):
    def __init__(self, message, *, object_key=None, image_key=None, artifact=None, stage='joint_support_publication'):
        super().__init__(message)
        self.object_key=object_key
        self.image_key=image_key
        self.artifact=artifact
        self.stage=stage


def publish_support(out_dir, handle, reference, *, object_key, image_key, width, height, joint, state):
    from .diagnostics import SUPPORT_FILE
    def fail(message):
        return PublicationError(message,object_key=object_key,image_key=image_key,artifact=SUPPORT_FILE)
    root=(Path(out_dir)/'.joint-spools').resolve()
    relative=Path(reference.relative_path)
    if relative.is_absolute() or '..' in relative.parts or len(relative.parts)!=1:
        raise fail('unsafe support spool reference')
    path=root/relative
    if (Path(out_dir)/'.joint-spools').is_symlink() or path.is_symlink() or path.resolve().parent!=root:
        raise fail('support spool escapes owned directory')
    if (reference.object_key,reference.width,reference.height,reference.support_status,reference.derived_status)!=(object_key,width,height,joint.support_status,joint.derived_status):
        raise fail('support spool metadata mismatch')
    checkpoint=handle.tell()
    count=state['provisional_committed_rows']
    flushing=False
    try:
        size=0;digest=hashlib.sha256();last=b''
        with path.open('rb') as source:
            for chunk in iter(lambda:source.read(1024*1024),b''):
                size+=len(chunk);digest.update(chunk);last=chunk[-1:]
                view=memoryview(chunk)
                while view:
                    written=handle.write(view)
                    if not written: raise OSError('short support write')
                    view=view[written:]
        if size!=reference.expected_bytes or digest.hexdigest()!=reference.sha256 or last!=b'\n':
            raise fail('support spool size/digest mismatch')
        flushing=True
        handle.flush()
        flushing=False
        state['provisional_committed_rows']=count+1
    except BaseException as exc:
        try:
            handle.seek(checkpoint);handle.truncate(checkpoint);handle.seek(checkpoint)
            state['provisional_committed_rows']=count
        except BaseException as rollback:
            state.update(validity='invalid',reason=f'rollback failed: {rollback}')
        if flushing:
            state.update(validity='invalid',reason=f'flush failed: {exc}')
        if isinstance(exc,KeyboardInterrupt):raise
        if isinstance(exc,PublicationError):raise
        raise fail(str(exc)) from exc
    path.unlink()

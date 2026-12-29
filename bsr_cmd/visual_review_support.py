"""Review image preparation and request budgets."""

import base64
import io
import threading

from .review_artifacts import ReviewCache
from .visual_evidence import load_evidence_image


def request_image(path, reverse, edge):
    """Present original pixels at readable size; no generated details or cropping."""
    from PIL import Image, ImageOps
    image, _ = load_evidence_image(path)
    try:
        if reverse:
            mirrored = ImageOps.mirror(image)
            image.close()
            image = mirrored
        scale = edge / min(image.size)
        enlarged = image.resize((round(image.width * scale), round(image.height * scale)),
                               Image.Resampling.NEAREST if reverse else Image.Resampling.BICUBIC)
        try:
            buffer = io.BytesIO()
            enlarged.save(buffer, format='PNG')
        finally:
            enlarged.close()
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
    finally:
        image.close()


class BudgetedCache(ReviewCache):
    """Reserve a physical request before sending, including retries and resumptions."""
    def __init__(self, path, signature, maximum):
        super().__init__(path, signature)
        if type(maximum) is not int or maximum < 0:
            self.close()
            raise ValueError('max-requests must be a nonnegative integer')
        self.maximum = maximum
        self.authentication_failed = threading.Event()
        self.db.execute('CREATE TABLE IF NOT EXISTS requests (sample TEXT, stage TEXT, attempt INTEGER)')
        self.db.commit()

    def used(self):
        with self.lock:
            return self.db.execute('SELECT count(*) FROM requests').fetchone()[0]

    def stage_used(self, sample, stage):
        with self.lock:
            return self.db.execute('SELECT count(*) FROM requests WHERE sample=? AND stage=?',
                                   (str(sample), stage)).fetchone()[0]

    def reserve(self, sample, stage, attempt):
        with self.lock, self.db:
            if self.db.execute('SELECT count(*) FROM requests').fetchone()[0] >= self.maximum:
                return False
            self.db.execute('INSERT INTO requests VALUES (?,?,?)', (str(sample), stage, attempt))
        return True

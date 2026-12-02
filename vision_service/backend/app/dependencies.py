from .config import get_settings
from .queue import make_geometry_queue
from .state import make_state_store
from .storage import make_storage


def settings():
    return get_settings()


def storage():
    return make_storage(settings())


def state():
    return make_state_store(settings())


def queue():
    return make_geometry_queue(settings())

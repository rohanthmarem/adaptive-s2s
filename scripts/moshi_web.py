import multiprocessing
import signal

from local_gpu import acquire_gpu


def main():
    with acquire_gpu("moshi-local"):
        from moshi_mlx import local_web

        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            local_web.main()
        finally:
            children = multiprocessing.active_children()
            for child in children:
                child.terminate()
            for child in children:
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join()


if __name__ == "__main__":
    main()

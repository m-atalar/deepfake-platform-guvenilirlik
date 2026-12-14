"""Betik calistigi surece Windows'un uykuya gecmesini engeller (kalici ayar degistirmez)."""
import ctypes
import os


def keep_awake():
    if os.name == "nt":
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; islem bitince kendiliginden kalkar
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

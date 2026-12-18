"""Errors in what the user asked for, shown by the command line as one line."""


class InputError(ValueError):
    """The input or an option is not usable: no program error, so no traceback."""


class MissingCodecError(InputError):
    """A file needs a decoder this install lacks (imagecodecs, which eubi-bridge-lite does
    not install since Workplan DEP3): one line naming the fix, no traceback."""


#: how to add the decoders micro-reader leaves to tifffile and imagecodecs
CODECS_FIX = ('pip install imagecodecs (the codecs extra: pip install "eubi-bridge-lite[codecs]" '
              'or "eubi-bridge[codecs]")')


class TasksFailedError(RuntimeError):
    """Some conversions of a run failed, each named in an ERROR line as it failed: the
    command line ends with this one line and exit code 1, no traceback (a RuntimeError,
    as before, for scripts that catch it)."""

"""Reserved MPE adapter; the published experiment registry has no MPE tasks."""


def get_env_spec(*args, **kwargs):
    raise NotImplementedError('Choose a supported task with `rhappo list`; MPE is a reserved adapter.')

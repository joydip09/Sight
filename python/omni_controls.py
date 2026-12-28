"""Shared command schema, deliberately free of OpenCV and model imports."""
import re

DEFAULTS = dict(omni_mode='off',omni_query='cup, laptop, mouse, cell phone',spectre='normal',split=100,
                depth_view='off', pose_enabled=False, mesh_enabled=False, timeline_enabled=False)
ACTIONS = {'object_id','object_label','new_example','anchor_text'}
FIELDS = set(DEFAULTS) | ACTIONS


def validate(command):
    values = {key:command[key] for key in FIELDS if key in command}
    for key, options in [('omni_mode',('off','fixed','text','example')),
                         ('spectre',('normal','edges','flow','trails','heat','masks')),
                         ('depth_view',('off','depth','cloud'))]:
        if key in values and values[key] not in options:
            raise ValueError(f'Invalid {key}')
    for key, maximum in [('omni_query',160), ('object_label',40), ('anchor_text',120)]:
        if key in values:
            v=values[key]
            if not isinstance(v,str) or len(v)>maximum or not v.isprintable():
                raise ValueError(f'Invalid {key}')
            values[key]=v.strip()
    if 'object_id' in values and not re.fullmatch(r'none|obj-[1-9][0-9]{0,11}',str(values['object_id'])):
        raise ValueError('Invalid object ID')
    if 'object_label' in values and 'object_id' not in values:
        raise ValueError('Select an object first')
    if 'new_example' in values and type(values['new_example']) is not bool:
        raise ValueError('Invalid example control')
    for key in ('pose_enabled', 'mesh_enabled', 'timeline_enabled'):
        if key in values and type(values[key]) is not bool:
            raise ValueError(f'Invalid {key}')
    if 'split' in values and (type(values['split']) is not int or not 0<=values['split']<=100):
        raise ValueError('Split must be 0–100')
    return values

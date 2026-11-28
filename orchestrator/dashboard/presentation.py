"""Presentation derives from execution events, never from speculative model text."""
def transition(event, data):
    item = str(data.get('object') or 'object').replace('soft_ball', 'ball').replace('_', ' ')
    if event == 'stage':
        stage = data['stage']
        text = {'preflight': 'Checking robot readiness.', 'home': 'Returning home.',
                'observe': 'Looking for the requested objects.', 'pick': f'Picking {item}.',
                'transit': f'Moving {item} to the inspection camera.',
                'inspect': f'Checking if {item} is visible close to the camera.', 'box': 'Checking the box.',
                'place': f'Moving {item} to the box.', 'lid': 'Closing the box.'}.get(stage)
        if text:
            return {'stage': stage, 'text': text, 'view': 'pick' if stage == 'pick' else
                    ('overview' if stage in ('transit','inspect','box','place','lid') else 'wrist')}
    if event == 'place_release_start':
        return {'stage': 'release', 'view': 'overview', 'text': f'Dropping {item} in the box.'}
    if event == 'pick_retry':
        return {'stage': 'retry', 'view': 'wrist', 'text': f'The {item} was not visible close to the camera. Trying again.',
                'speech': 'Process failed.'}
    if event == 'grasp_check' and data.get('picked'):
        return {'stage': 'confirmed', 'view': 'overview', 'text': f'{item.capitalize()} visible close to the camera.'}
    if event == 'dashboard_end':
        status = data.get('status')
        finished = ('Box-closing routine finished.' if str(data.get('summary','')).startswith('box-closing routine')
                    else 'Packing routine finished.')
        return {'stage': status, 'view': 'overview', 'terminal': True,
                'speech': 'Process failed.' if status in ('failed', 'incomplete') else
                          (finished if status == 'done' else 'Process aborted.'),
                'text': (finished if status == 'done' else
                         f'Mission {status}. ' + str(data.get('summary', '')).replace('_', ' '))}
    return None

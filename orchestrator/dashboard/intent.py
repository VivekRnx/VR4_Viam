"""Language selects a supported workflow; execution retains all state guards."""
import json
import re
from ..config import pick_objects
from ..order import LEAVE_OPEN_RE, is_close_only_order, parse_order, requests_box_closure

async def interpret(text, brain, skills, model):
    text = re.sub(r'^\s*hey[ ,]+robot[ ,.!:]*', '', text, flags=re.I).strip()
    if is_close_only_order(text):
        return 'close the box'
    objects = pick_objects(skills)
    if re.search(r'\binspect\b', text, re.I):
        request = parse_order(text, objects)
        if not request.ok or not request.inspect_place:
            raise ValueError('; '.join(request.rejected) or 'Please name the object to inspect and place.')
        return 'inspect ' + (objects[request.requested[0]].item or request.requested[0]) + ' and place it in the box'
    if hasattr(brain, 'client'):
        schema = {'type':'object', 'properties': {
            'objects': {'type':'array','items':{'type':'string','enum':list(objects)}},
            'close_box': {'type':'boolean'}, 'clarification': {'type':'string'}},
            'required':['objects','close_box','clarification'], 'additionalProperties':False}
        response = await brain.client.messages.create(model=model, max_tokens=600,
            output_config={'format':{'type':'json_schema','schema':schema}},
            system=('Interpret a packing request using only these objects: '+
                    json.dumps({k:s.item for k,s in objects.items()})+
                    '. Select objects in requested order and whether to close the box. '
                    '"pack the <object>", "pack <object>" and "and pack it" all mean place the '
                    'requested objects and then CLOSE THE BOX. "place" or "put" alone does not '
                    'imply closure. An explicit request to leave the box open overrides packing closure. '
                    'Unsupported actions, unknown objects, negation, multiple copies of an object, '
                    'or ambiguous references require a clarification and no execution. '
                    'Only workflow: pick each object, inspect grasp, place, optionally close box. '
                    'No poses, joint angles or other actions. Empty clarification means unambiguous.'),
            messages=[{'role':'user','content':text}])
        if response.stop_reason in ('refusal','max_tokens'):
            raise ValueError('I could not interpret that request. Please rephrase it.')
        result = json.loads(''.join(b.text for b in response.content if b.type == 'text'))
        if result['clarification']:
            raise ValueError(result['clarification'])
        ids = result['objects']
        if not ids or len(ids) != len(set(ids)) or any(i not in objects for i in ids):
            raise ValueError('Please name one or more supported objects, once each.')
        canonical = 'place ' + ' and '.join(objects[i].item or i for i in ids)
        # Preserve the user's definition even when the language model omits closure.
        if not LEAVE_OPEN_RE.search(text) and (result['close_box'] or requests_box_closure(text)):
            canonical += ' and close the box'
    else:
        canonical = text
    request = parse_order(canonical, objects)
    if not request.ok:
        raise ValueError('; '.join(request.rejected) or 'Which supported object should I place in the box?')
    return canonical

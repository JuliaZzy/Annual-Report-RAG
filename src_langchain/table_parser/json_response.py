"""Strict JSON with one bounded, syntax-only trailing-comma repair."""
import json
import re


class ResponseJSONError(ValueError):
    pass


class ResponseTruncated(ResponseJSONError):
    pass


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ResponseJSONError('Duplicate JSON key: '+key)
        result[key] = value
    return result


def _constant(value):
    raise ResponseJSONError('Non-finite JSON constant: '+value)


def _without_trailing_commas(text):
    result, quoted, escaped = [], False, False
    for index, char in enumerate(text):
        if not quoted and char == ',':
            following = index+1
            while following < len(text) and text[following].isspace():
                following += 1
            if following < len(text) and text[following] in ']}':
                continue
        result.append(char)
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
    return ''.join(result)


def parse_response(raw, truncated=False, repairs=None):
    if truncated:
        raise ResponseTruncated('Model response truncated; reduce scope instead of repeating the request')
    if not isinstance(raw, str) or len(raw) > 1000000:
        raise ResponseJSONError('Invalid or oversized JSON response')
    text = raw.strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.I | re.S)
    text = fence[1] if fence else text
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except json.JSONDecodeError as original:
        repaired = _without_trailing_commas(text)
        if repaired != text:
            try:
                value = json.loads(repaired, object_pairs_hook=_pairs, parse_constant=_constant)
                if repairs is not None:
                    repairs.append('removed_trailing_commas')
                return value
            except json.JSONDecodeError:
                pass
        raise ResponseJSONError('Invalid JSON: '+str(original)) from original

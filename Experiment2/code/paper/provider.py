"""DeepSeek account preferences; the credential never enters a workspace."""

import ctypes as c
import os
import sys

from . import profile

MODELS = {"Flash": "deepseek-flash", "Pro": "deepseek-v4-pro"}
EFFORTS = ("off", "low", "high", "max")
_session_key = ""


def _keychain(value=None):
    # Use Security.framework directly, keeping the key out of command arguments.
    security = c.CDLL("/System/Library/Frameworks/Security.framework/Security")
    cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    item, data, size = c.c_void_p(), c.c_void_p(), c.c_uint32()
    service, account = b"papyra", b"deepseek"
    fields = (None, len(service), service, len(account), account)
    status = security.SecKeychainFindGenericPassword(
        *fields, c.byref(size), c.byref(data), c.byref(item)
    )
    if status == -25300:
        if value is None:
            return ""
        status = security.SecKeychainAddGenericPassword(
            *fields, len(value), value, None
        )
    elif not status:
        try:
            if value is None:
                return c.string_at(data, size.value).decode()
            status = security.SecKeychainItemModifyAttributesAndData(
                item, None, len(value), value
            )
        finally:
            security.SecKeychainItemFreeContent(None, data)
            cf.CFRelease(item)
    if status:
        raise RuntimeError(f"Keychain ({status})")


def connect(key):
    global _session_key
    if not key or not key.isascii() or any(ch.isspace() for ch in key):
        raise ValueError("Invalid API Key")
    persist = sys.platform == "darwin"
    if persist:
        _keychain(key.encode())
    select(keychain=persist)
    _session_key = key
    return persist


def select(**changes):
    prefs = profile.read("providers.json", {})
    prefs.update(changes)
    if (
        prefs.get("model", "Flash") not in MODELS
        or prefs.get("effort", "high") not in EFFORTS
    ):
        raise ValueError("DeepSeek")
    profile.save("providers.json", prefs)


def settings():
    prefs = profile.read("providers.json", {})
    key = _session_key or os.getenv("DEEPSEEK_API_KEY")
    if not key and prefs.get("keychain") and sys.platform == "darwin":
        key = _keychain()
    if not key:
        return {}
    name = prefs.get("model", "Flash")
    model = MODELS[name]
    return dict(
        deepseek=name,
        effort=prefs.get("effort", "high"),
        env=dict(
            base_url_env="https://api.deepseek.com",
            api_key_env=key,
            model_env=model,
            vision_model_env=model if name == "Flash" else "",
        ),
        cloud=dict(allow_text=True, allow_images=name == "Flash"),
        limits=dict(
            requests_per_task=8,
            context_tokens=16000,
            tool_calls_per_task=16,
            images_per_task=2,
            timeout_seconds=90,
        ),
    )


def params(cfg):
    if not cfg.get("deepseek"):
        return {"max_tokens": 1800}
    effort = cfg["effort"]
    body = {"thinking": {"type": "disabled" if effort == "off" else "enabled"}}
    if effort != "off":
        body["reasoning_effort"] = effort
    return {"extra_body": body, "max_tokens": 8192}

import base64
import os
import tempfile

import certifi


def append_custom_certificate(custom_ca: str) -> None:
    with open(certifi.where(), "ab") as outfile:
        outfile.write(base64.b64decode(custom_ca))

    os.environ["WEBSOCKET_CLIENT_CA_BUNDLE"] = certifi.where()


def create_temporary_certificate(custom_ca: str) -> None:
    with open(certifi.where(), "rb") as base_cert:
        base_cert_content = base_cert.read()

    custom_ca_bytes = base64.b64decode(custom_ca)

    # Create a private temporary file (0600, unique name) rather than a fixed /tmp path.
    # delete=False is needed so CA env vars and certifi.where() keep working.
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix="custom_ca_", suffix=".pem", delete=False
    ) as outfile:
        outfile.write(base_cert_content)
        outfile.write(custom_ca_bytes)
        cert_path = outfile.name

    os.environ["REQUESTS_CA_BUNDLE"] = cert_path
    os.environ["WEBSOCKET_CLIENT_CA_BUNDLE"] = cert_path
    certifi.where = lambda: cert_path


def add_custom_certificate(custom_ca: str) -> bool:
    if not custom_ca:
        return False

    # NOTE: Sometimes (Openshift) the certifi.where() is not writable, so we need to
    #       use a temporary file in case of PermissionError.
    try:
        append_custom_certificate(custom_ca)
    except OSError:
        create_temporary_certificate(custom_ca)

    return True

"""JWT authentication — wired via FastAPI's built-in security utilities.

How it composes:
    * :class:`fastapi.security.HTTPBearer` extracts the ``Authorization: Bearer <jwt>``
      header. FastAPI takes care of the header parsing.
    * :func:`verify_jwt` is a FastAPI dependency. Routes opt in by adding
      ``claims: JWTClaims = Depends(verify_jwt)``.
    * PyJWT decodes + verifies the HS256 signature against ``JWT_SECRET``.

Demo-friendliness:
    * Env toggle ``JWT_VERIFY=false`` skips signature verification (still parses
      the token so logs include the user_id). Useful for local demos when the
      client can't be configured with a token.
    * :func:`mint_token` and :func:`mint_cli` produce short-lived tokens for
      manual testing or for the Streamlit UI to auto-mint at startup.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from banking_rag.api.errors import BankingRAGError, ErrorCode
from banking_rag.config import get_settings

log = logging.getLogger("banking_rag.api.auth")


# =============================================================================
# CLAIMS — what we expect inside the JWT
# =============================================================================

class JWTClaims(BaseModel):
    """Minimal claim set we care about. Extra claims pass through silently."""

    sub: str                  # subject — the user identifier (required)
    iat: int | None = None
    exp: int | None = None
    iss: str | None = None
    aud: str | None = None


# =============================================================================
# DEPENDENCY — the FastAPI bit
# =============================================================================
#
# auto_error=False so we can return our own structured 401 instead of FastAPI's
# default "Not authenticated" string.

security = HTTPBearer(auto_error=False)


def verify_jwt(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> JWTClaims:
    """FastAPI dependency — verify the ``Authorization: Bearer <jwt>`` header.

    Raises:
        HTTPException(401): missing / malformed / expired / invalid token,
                            or token is missing the ``sub`` claim.

    Returns:
        Parsed :class:`JWTClaims`. Attach to the route handler with
        ``Depends(verify_jwt)``.
    """
    settings = get_settings()

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise BankingRAGError(ErrorCode.AUTH_MISSING_TOKEN)

    try:
        if settings.jwt_verify:
            payload = jwt.decode(
                credentials.credentials,
                settings.jwt_secret,
                algorithms=[settings.jwt_algorithm],
            )
        else:
            # Mock mode — still parse the shape, but skip signature check so
            # demos can run without provisioning a real secret/token pair.
            payload = jwt.decode(
                credentials.credentials,
                options={"verify_signature": False, "verify_exp": False},
            )
            log.warning("auth.jwt_verify_disabled",
                        extra={"hint": "set JWT_VERIFY=true for prod"})
    except jwt.ExpiredSignatureError:
        raise BankingRAGError(ErrorCode.AUTH_EXPIRED_TOKEN)
    except jwt.InvalidSignatureError as e:
        raise BankingRAGError(ErrorCode.AUTH_INVALID_SIGNATURE, detail=str(e))
    except jwt.DecodeError as e:
        # Structural issues — bad base64, wrong number of segments, etc.
        raise BankingRAGError(ErrorCode.AUTH_MALFORMED_TOKEN, detail=str(e))
    except jwt.InvalidTokenError as e:
        # Catch-all for any other PyJWT-defined token issue (e.g. audience).
        raise BankingRAGError(ErrorCode.AUTH_INVALID_SIGNATURE, detail=str(e))

    if "sub" not in payload:
        raise BankingRAGError(ErrorCode.AUTH_MISSING_SUB_CLAIM)

    return JWTClaims(**{k: payload[k] for k in JWTClaims.model_fields if k in payload})


# =============================================================================
# TOKEN MINTING — used by demos, by the Streamlit UI, and by the CLI
# =============================================================================

def mint_token(subject: str,
               ttl_seconds: int | None = None,
               **extra_claims: object) -> str:
    """Mint an HS256 JWT signed with ``JWT_SECRET``.

    Args:
        subject: the ``sub`` claim (user identifier).
        ttl_seconds: lifetime in seconds. Defaults to
            ``settings.jwt_default_ttl_seconds``.
        **extra_claims: any additional claims you want in the token.
    """
    settings = get_settings()
    ttl = ttl_seconds if ttl_seconds is not None else settings.jwt_default_ttl_seconds
    now = int(time.time())
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + ttl,
        "iss": settings.app_name,
        **extra_claims,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def mint_cli(argv: list[str] | None = None) -> int:
    """Console entry-point: ``banking-rag-mint-jwt``.

    Prints a JWT signed with the configured secret so you can test the API
    with curl::

        TOKEN=$(banking-rag-mint-jwt --subject demo)
        curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/ask ...
    """
    parser = argparse.ArgumentParser(
        description="Mint a JWT for the Banking Graph RAG API.",
    )
    parser.add_argument(
        "--subject",
        default="demo-user",
        help="JWT 'sub' claim (default: demo-user)",
    )
    parser.add_argument(
        "--ttl",
        type=int,
        default=86400,
        help="Token lifetime in seconds (default: 86400 = 1 day)",
    )
    args = parser.parse_args(argv)

    token = mint_token(args.subject, ttl_seconds=args.ttl)
    print(token)
    return 0


if __name__ == "__main__":
    sys.exit(mint_cli())

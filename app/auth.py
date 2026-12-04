"""Enterprise Authentication, Instant Redis Token Revocation, and OIDC/SSO Abstraction."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Callable, Protocol
from urllib.parse import urlencode
from uuid import uuid4

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import httpx
import jwt
from passlib.context import CryptContext
from pydantic import BaseModel, ConfigDict, Field

from .queue import InMemorySecurityState, SecurityStateStore
from .storage.base import RepositoryStore


pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer_scheme = HTTPBearer(auto_error=False)
DEMO_PASSWORD_HASH = pwd_context.hash("DemoPass!2026")

DEMO_USERS = [
    {
        "employee_id": "admin",
        "name": "系统管理员",
        "password_hash": DEMO_PASSWORD_HASH,
        "role": "admin",
        "department": "信息安全与内控部",
        "position": "系统管理员",
        "employee_type": "正式员工",
        "current_project": "ALL",
        "current_location": "总部",
        "project_scope": "ALL",
    },
    {
        "employee_id": "eng_alice",
        "name": "林工（工程部员工）",
        "password_hash": DEMO_PASSWORD_HASH,
        "role": "staff",
        "department": "工程管理部",
        "position": "项目工程师",
        "employee_type": "正式员工",
        "current_project": "华东新能源基地",
        "current_location": "上海",
        "project_scope": "CURRENT",
    },
    {
        "employee_id": "fin_bob",
        "name": "陈经理（财务内控部）",
        "password_hash": DEMO_PASSWORD_HASH,
        "role": "manager",
        "department": "财务内控部",
        "position": "部门经理",
        "employee_type": "正式员工",
        "current_project": "总部财务",
        "current_location": "北京",
        "project_scope": "ALL",
    },
]


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=128)


class CurrentUser(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str
    name: str
    role: str
    profile: dict[str, str]
    jti: str
    token_version: int
    auth_provider: str = "local"


class SSOProfile(BaseModel):
    employee_id: str
    name: str
    role: str = "staff"
    department: str = ""
    position: str = ""
    employee_type: str = "正式员工"
    current_project: str = ""
    current_location: str = ""
    project_scope: str = "CURRENT"


class IdentityProvider(Protocol):
    provider_name: str

    def authorize_url(self, state: str) -> str | None: ...
    def exchange_code(self, code: str) -> SSOProfile: ...


class LocalIdentityProvider:
    provider_name = "local"

    def authorize_url(self, state: str) -> str | None:
        return None

    def exchange_code(self, code: str) -> SSOProfile:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "当前未启用外部 OIDC/SSO 登录")


class OIDCIdentityProvider:
    """Standard OIDC Authorization Code adapter (compatible with Keycloak, ADFS, WeCom/DingTalk OIDC)."""

    provider_name = "oidc"

    def __init__(self, issuer: str, client_id: str, client_secret: str, redirect_uri: str):
        self.issuer = issuer.rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    def authorize_url(self, state: str) -> str:
        params = urlencode(
            {
                "response_type": "code",
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "scope": "openid profile email",
                "state": state,
            }
        )
        return f"{self.issuer}/protocol/openid-connect/auth?{params}"

    def exchange_code(self, code: str) -> SSOProfile:
        if not self.issuer or not self.client_id:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "OIDC 配置不完整")
        token_resp = httpx.post(
            f"{self.issuer}/protocol/openid-connect/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri,
            },
            timeout=15.0,
        )
        token_resp.raise_for_status()
        access_token = token_resp.json()["access_token"]
        userinfo_resp = httpx.get(
            f"{self.issuer}/protocol/openid-connect/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15.0,
        )
        userinfo_resp.raise_for_status()
        claims = userinfo_resp.json()
        return SSOProfile(
            employee_id=str(claims.get("employee_id") or claims["sub"]),
            name=str(claims.get("name") or claims.get("preferred_username") or claims["sub"]),
            role=str(claims.get("role") or "staff"),
            department=str(claims.get("department") or ""),
            position=str(claims.get("position") or ""),
            employee_type=str(claims.get("employee_type") or "正式员工"),
            current_project=str(claims.get("current_project") or ""),
            current_location=str(claims.get("current_location") or ""),
            project_scope=str(claims.get("project_scope") or "CURRENT"),
        )


class AuthService:
    def __init__(
        self,
        store: RepositoryStore,
        secret_key: str,
        *,
        expires_minutes: int = 60,
        security_state: SecurityStateStore | None = None,
        idp: IdentityProvider | None = None,
        seed_demo_users: bool = True,
    ):
        self.store = store
        self.secret_key = secret_key
        self.expires_minutes = expires_minutes
        self.security = security_state or InMemorySecurityState()
        self.idp = idp or LocalIdentityProvider()
        if seed_demo_users:
            self.store.bootstrap_users(DEMO_USERS)

    def _issue_token(self, user_record: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(UTC)
        jti = str(uuid4())
        payload = {
            "sub": user_record["employee_id"],
            "role": user_record["role"],
            "token_version": int(user_record["token_version"]),
            "jti": jti,
            "iat": now,
            "exp": now + timedelta(minutes=self.expires_minutes),
        }
        token = jwt.encode(payload, self.secret_key, algorithm="HS256")
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in_seconds": self.expires_minutes * 60,
            "user": {
                "username": user_record["employee_id"],
                "name": user_record["name"],
                "role": user_record["role"],
                "auth_provider": user_record.get("auth_provider", "local"),
                **user_record["profile"],
            },
        }

    def login_local(self, body: LoginRequest, client_ip: str) -> dict[str, Any]:
        rate_key = f"{body.username}:{client_ip}"
        if self.security.is_rate_limited(rate_key, max_failures=5, window_seconds=60):
            self.store.audit("LOGIN", "DENIED", actor_id=body.username, source_ip=client_ip, reason="rate_limited")
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "登录失败次数过多，请稍后再试")

        record = self.store.get_user(body.username)
        valid = bool(record and record["active"] and pwd_context.verify(body.password, record["password_hash"]))
        if not valid:
            self.security.record_failure(rate_key, window_seconds=60)
            self.store.audit("LOGIN", "DENIED", actor_id=body.username, source_ip=client_ip, reason="invalid_credentials")
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "账号或密码错误")

        self.security.clear_failures(rate_key)
        self.store.audit("LOGIN", "SUCCESS", actor_id=record["employee_id"], actor_role=record["role"], source_ip=client_ip)
        return self._issue_token(record)

    def login_oidc_callback(self, code: str, client_ip: str) -> dict[str, Any]:
        sso_profile = self.idp.exchange_code(code)
        record = self.store.upsert_user(
            {
                **sso_profile.model_dump(),
                "auth_provider": self.idp.provider_name,
                "active": True,
            }
        )
        self.store.audit(
            "SSO_LOGIN",
            "SUCCESS",
            actor_id=record["employee_id"],
            actor_role=record["role"],
            source_ip=client_ip,
            details={"provider": self.idp.provider_name},
        )
        return self._issue_token(record)

    def logout(self, user: CurrentUser) -> None:
        self.security.revoke_jti(user.jti, ttl_seconds=self.expires_minutes * 60)
        self.store.audit("LOGOUT", "SUCCESS", actor_id=user.username, actor_role=user.role)

    def revoke_user_sessions(self, employee_id: str, actor_id: str) -> int:
        """Instantly invalidate all active JWTs for a user across all API replicas via DB + Redis."""
        new_version = self.store.bump_token_version(employee_id)
        self.security.set_min_token_version(employee_id, new_version)
        self.store.audit(
            "USER_REVOKE_SESSIONS",
            "SUCCESS",
            actor_id=actor_id,
            target_type="user",
            target_id=employee_id,
            details={"new_token_version": new_version},
        )
        return new_version

    def get_current_user(
        self, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)]
    ) -> CurrentUser:
        if not credentials or credentials.scheme.lower() != "bearer":
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "未授权，请先登录")
        try:
            claims = jwt.decode(
                credentials.credentials,
                self.secret_key,
                algorithms=["HS256"],
                options={"require": ["sub", "role", "token_version", "jti", "exp"]},
            )
            jti = str(claims["jti"])
            if self.security.is_jti_revoked(jti):
                raise ValueError("jti revoked")
            employee_id = str(claims["sub"])
            token_ver = int(claims["token_version"])
            cached_min_ver = self.security.get_min_token_version(employee_id)
            if cached_min_ver is not None and token_ver < cached_min_ver:
                raise ValueError("token version revoked in cache")
            record = self.store.get_user(employee_id)
            if not record or not record["active"] or token_ver != int(record["token_version"]):
                raise ValueError("stale or inactive user")
            return CurrentUser(
                username=record["employee_id"],
                name=record["name"],
                role=record["role"],
                profile=record["profile"],
                jti=jti,
                token_version=token_ver,
                auth_provider=record.get("auth_provider", "local"),
            )
        except (jwt.InvalidTokenError, ValueError, TypeError, KeyError):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "登录凭证已失效，请重新登录") from None

    def require_roles(self, *roles: str) -> Callable:
        def _dep(user: CurrentUser = Depends(self.get_current_user)) -> CurrentUser:
            if user.role not in roles:
                raise HTTPException(status.HTTP_403_FORBIDDEN, "权限不足")
            return user

        return _dep

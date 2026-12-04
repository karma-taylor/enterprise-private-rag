from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
import pytest

from app.auth import AuthService, LoginRequest, OIDCIdentityProvider, SSOProfile
from app.gateway import GatewayError, OpenAICompatibleLLMGateway, is_private_endpoint
from app.queue import InMemorySecurityState
from app.storage.memory_sqlite import SQLiteStore


def test_instant_token_revocation_and_logout(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "auth.db")
    sec = InMemorySecurityState()
    auth = AuthService(store, secret_key="a" * 40, security_state=sec, seed_demo_users=True)

    login_res = auth.login_local(LoginRequest(username="eng_alice", password="DemoPass!2026"), "127.0.0.1")
    token = login_res["access_token"]
    creds = SimpleNamespace(scheme="Bearer", credentials=token)

    user = auth.get_current_user(creds)
    assert user.username == "eng_alice"

    # Admin revokes all sessions for eng_alice -> immediate 401
    new_ver = auth.revoke_user_sessions("eng_alice", actor_id="admin")
    assert new_ver == 2
    with pytest.raises(HTTPException) as exc:
        auth.get_current_user(creds)
    assert exc.value.status_code == 401

    # New login works, then logout revokes single JTI immediately
    login_res2 = auth.login_local(LoginRequest(username="eng_alice", password="DemoPass!2026"), "127.0.0.1")
    creds2 = SimpleNamespace(scheme="Bearer", credentials=login_res2["access_token"])
    user2 = auth.get_current_user(creds2)
    auth.logout(user2)
    with pytest.raises(HTTPException) as exc2:
        auth.get_current_user(creds2)
    assert exc2.value.status_code == 401


def test_oidc_sso_provider_provisions_user(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "sso.db")

    class FakeOIDC(OIDCIdentityProvider):
        def exchange_code(self, code: str) -> SSOProfile:
            assert code == "auth-code-123"
            return SSOProfile(
                employee_id="sso_user_01",
                name="王总（SSO）",
                role="manager",
                department="法务合规部",
                current_location="北京",
            )

    idp = FakeOIDC("https://sso.corp.internal/realms/main", "rag-client", "sec", "http://localhost:8000/cb")
    assert "sso.corp.internal" in idp.authorize_url("state-xyz")

    auth = AuthService(store, secret_key="b" * 40, idp=idp, seed_demo_users=False)
    res = auth.login_oidc_callback("auth-code-123", "10.0.0.8")
    assert res["user"]["username"] == "sso_user_01"
    assert res["user"]["department"] == "法务合规部"
    assert res["user"]["auth_provider"] == "oidc"


def test_llm_gateway_private_vs_external_egress_guard() -> None:
    assert is_private_endpoint("http://ollama:11434/v1") is True
    assert is_private_endpoint("http://192.168.10.25:8000/v1") is True
    assert is_private_endpoint("https://api.deepseek.com/v1") is False

    cloud_gw = OpenAICompatibleLLMGateway(
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test",
        model_name="deepseek-chat",
        external_llm_approved=False,
    )
    with pytest.raises(GatewayError) as exc:
        cloud_gw.complete_json([{"role": "user", "content": "hi"}])
    assert exc.value.code == "EXTERNAL_LLM_NOT_APPROVED"

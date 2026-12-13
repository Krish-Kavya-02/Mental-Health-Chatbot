"""Regression: successful fallback login must be visible to a fresh client."""
from ai_engine.llm.oauth import ChatGPTOAuthClient, PLAN_SCOPE
from ai_engine.llm.storage import CredentialStore, EncryptedFileBackend, KeyringBackend


class ReadOnlyKeyring:
    def get_password(self, *args):
        return None
    def set_password(self, *args):
        raise RuntimeError('keyring write unavailable')
    def delete_password(self, *args):
        pass


def test_fallback_login_survives_empty_readable_keyring_after_restart(tmp_path, monkeypatch):
    path = tmp_path / 'credentials.json'
    monkeypatch.setenv('CHATGPT_OAUTH_STORAGE_PATH', str(path))
    keyring = KeyringBackend(keyring_module=ReadOnlyKeyring())
    original = CredentialStore(keyring_backend=keyring)
    original.save_record('test-client', {'access_token':'test-token-not-real', 'scopes':[PLAN_SCOPE], 'plan_access':True})
    assert original.backend_name == 'encrypted_file'
    restarted = ChatGPTOAuthClient(storage=CredentialStore(keyring_backend=keyring))
    assert restarted.status()['connected'] is True
    assert restarted.status()['plan_access'] is True
    assert restarted.storage.backend_name == 'encrypted_file'
    restarted.storage.clear_tokens()
    after_logout = ChatGPTOAuthClient(storage=CredentialStore(keyring_backend=keyring))
    assert after_logout.status()['connected'] is False


def test_explicit_keyring_logout_does_not_resurrect_old_fallback(tmp_path, monkeypatch):
    import json
    path = tmp_path / 'credentials.json'
    monkeypatch.setenv('CHATGPT_OAUTH_STORAGE_PATH', str(path))
    CredentialStore(file_path=path).save_record('old', {'access_token':'old-test-token', 'scopes':[PLAN_SCOPE]})
    class SignedOutKeyring(ReadOnlyKeyring):
        def get_password(self, *args):
            return json.dumps({'registrations': {'new': {'client_id':'new', 'scopes':[]}}, 'active_client_id':None})
    store = CredentialStore(keyring_backend=KeyringBackend(keyring_module=SignedOutKeyring()))
    assert store.get_active_client_id() is None
    assert store.backend_name == 'keyring'
    assert ChatGPTOAuthClient(storage=store).status()['connected'] is False

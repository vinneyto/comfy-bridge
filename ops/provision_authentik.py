"""Run inside Authentik's shell. Do not output client credentials."""

import json
from django.db import transaction
from authentik.core.apps import AppAccessWithoutBindings
from authentik.core.models import Application, User
from authentik.crypto.models import CertificateKeyPair
from authentik.flows.models import Flow
from authentik.policies.engine import PolicyEngine
from authentik.policies.expression.models import ExpressionPolicy
from authentik.policies.models import PolicyBinding, PolicyEngineMode
from authentik.providers.oauth2.models import (ClientType, GrantType, IssuerMode, OAuth2Provider,
    RedirectURI, RedirectURIMatchingMode, ScopeMapping, SubModes)
from authentik.stages.authenticator_validate.models import AuthenticatorValidateStage

SLUG = "comfy-bridge"
NAME = "Comfy Bridge Native CLI"
CLIENT = "comfy-bridge-native"
CALLBACK = "http://127.0.0.1:8766/callback"
SCOPE = "comfy_bridge_worker"
POLICY = "Comfy Bridge require S256 authorization code"
GRANTS = [GrantType.AUTHORIZATION_CODE, GrantType.REFRESH_TOKEN]
SCOPES = {"openid", SCOPE, "offline_access"}
OFFLINE_MAPPING = "goauthentik.io/providers/oauth2/scope-offline_access"
EXPRESSION = '''challenge = request.context.get("oauth_code_challenge")
return bool(
    request.context.get("oauth_grant_type") == "authorization_code"
    and request.context.get("oauth_code_challenge_method") == "S256"
    and isinstance(challenge, str) and len(challenge) == 43
    and all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in challenge)
    and request.context.get("oauth_max_age") in (0, 60)
    and request.context.get("oauth_redirect_uri") == "http://127.0.0.1:8766/callback"
    and set(request.context.get("oauth_scopes", ())) in (
        {"openid", "comfy_bridge_worker"}, {"openid", "comfy_bridge_worker", "offline_access"}
    )
)
'''


def policy_result(app, user, **kwargs):
    p = PolicyEngine(app, user)
    p.empty_result = False
    p.use_cache = False
    p.request.context.update(kwargs)
    p.build()
    return p.result.passing


def main():
    owner = User.objects.get(username="vinneyto", is_active=True)
    assert AppAccessWithoutBindings.get() is False
    mfa = AuthenticatorValidateStage.objects.get(name="default-authentication-mfa-validation")
    assert (mfa.device_classes, mfa.not_configured_action, mfa.last_auth_threshold,
            mfa.webauthn_user_verification) == (["webauthn"], "deny", "seconds=0", "required")
    with transaction.atomic():
        offline = ScopeMapping.objects.get(managed=OFFLINE_MAPPING, scope_name="offline_access")
        provider = OAuth2Provider.objects.filter(name=NAME).first()
        if provider is None:
            assert not OAuth2Provider.objects.filter(client_id=CLIENT).exists()
            assert not Application.objects.filter(slug=SLUG).exists()
            assert not ScopeMapping.objects.filter(scope_name=SCOPE).exists()
            assert not ExpressionPolicy.objects.filter(name=POLICY).exists()
            scope = ScopeMapping.objects.create(name="Comfy Bridge worker only", scope_name=SCOPE,
                description="Connect the local ComfyUI worker to your Comfy Bridge", expression="return {}")
            provider = OAuth2Provider(name=NAME, client_id=CLIENT, client_type=ClientType.PUBLIC,
                client_secret="", grant_types=GRANTS, issuer_mode=IssuerMode.PER_PROVIDER,
                sub_mode=SubModes.USER_UUID, include_claims_in_id_token=False,
                access_code_validity="minutes=1", access_token_validity="minutes=30",
                refresh_token_validity="hours=12", refresh_token_threshold="seconds=0",
                refresh_token_revoke_family_on_reuse=True, refresh_token_reuse_grace_period="seconds=0",
                authentication_flow=Flow.objects.get(slug="default-authentication-flow"),
                authorization_flow=Flow.objects.get(slug="default-provider-authorization-implicit-consent"),
                invalidation_flow=Flow.objects.get(slug="default-provider-invalidation-flow"),
                signing_key=CertificateKeyPair.objects.get(name="authentik Self-signed Certificate"))
            provider.redirect_uris = [RedirectURI(RedirectURIMatchingMode.STRICT, CALLBACK)]
            provider.full_clean(exclude=["backchannel_application", "encryption_key"])
            provider.save()
            provider.property_mappings.set([ScopeMapping.objects.get(scope_name="openid"), scope, offline])
            app = Application.objects.create(name="Comfy Bridge CLI", slug=SLUG, provider=provider,
                meta_hide=True, policy_engine_mode=PolicyEngineMode.MODE_ALL)
            policy = ExpressionPolicy.objects.create(name=POLICY, expression=EXPRESSION)
            PolicyBinding.objects.create(target=app, user=owner, order=0)
            PolicyBinding.objects.create(target=app, policy=policy, order=1, failure_result=False)
        app = Application.objects.get(slug=SLUG, provider=provider, meta_hide=True)
        assert provider.client_id == CLIENT and provider.client_type == ClientType.PUBLIC
        if provider.grant_types == [GrantType.AUTHORIZATION_CODE]:
            assert set(ScopeMapping.objects.filter(provider=provider).values_list("scope_name", flat=True)) == {"openid", SCOPE}
            provider.grant_types = GRANTS
            provider.refresh_token_validity = "hours=12"
            provider.refresh_token_threshold = "seconds=0"
            provider.refresh_token_revoke_family_on_reuse = True
            provider.refresh_token_reuse_grace_period = "seconds=0"
            provider.save(update_fields=["grant_types", "refresh_token_validity", "refresh_token_threshold",
                "refresh_token_revoke_family_on_reuse", "refresh_token_reuse_grace_period"])
            provider.property_mappings.add(offline)
        # Permit the old client's stricter max_age=0 until it is replaced, and
        # upgrade only the exact policy created by an earlier release.
        prior = EXPRESSION.replace('    and set(request.context.get("oauth_scopes", ())) in (\n'
                                   '        {"openid", "comfy_bridge_worker"}, {"openid", "comfy_bridge_worker", "offline_access"}\n'
                                   '    )\n', '    and set(request.context.get("oauth_scopes", ())) == {"openid", "comfy_bridge_worker"}\n')
        former = prior.replace('    and request.context.get("oauth_max_age") in (0, 60)\n',
                                    '    and request.context.get("oauth_max_age") == 0\n')
        initial = former.replace('    and request.context.get("oauth_max_age") == 0\n', '')
        previous = ExpressionPolicy.objects.filter(name=POLICY, expression__in=[initial, former, prior]).first()
        if previous is not None:
            assert list(PolicyBinding.objects.filter(policy=previous).values_list("target_id", flat=True)) == [app.pk]
            previous.expression = EXPRESSION
            previous.save(update_fields=["expression"])
        policy = ExpressionPolicy.objects.get(name=POLICY, expression=EXPRESSION)
        assert provider.client_id == CLIENT and provider.client_type == ClientType.PUBLIC
        assert not provider.client_secret and provider.grant_types == GRANTS
        assert provider.issuer_mode == IssuerMode.PER_PROVIDER and provider.sub_mode == SubModes.USER_UUID
        assert not provider.include_claims_in_id_token and provider.jwt_alg == "RS256"
        assert provider.authentication_flow.slug == "default-authentication-flow"
        assert provider.access_code_validity == "minutes=1" and provider.access_token_validity == "minutes=30"
        assert provider.refresh_token_validity == "hours=12" and provider.refresh_token_threshold == "seconds=0"
        assert provider.refresh_token_revoke_family_on_reuse and provider.refresh_token_reuse_grace_period == "seconds=0"
        assert provider.redirect_uris == [RedirectURI(RedirectURIMatchingMode.STRICT, CALLBACK)]
        assert provider.property_mappings.filter(pk=offline.pk).exists()
        assert set(ScopeMapping.objects.filter(provider=provider).values_list("scope_name", flat=True)) == SCOPES
        assert ScopeMapping.objects.get(scope_name=SCOPE).expression == "return {}"
        assert app.policy_engine_mode == PolicyEngineMode.MODE_ALL
        bindings = list(PolicyBinding.objects.filter(target=app).order_by("order").values_list(
            "user_id", "policy_id", "enabled", "negate"))
        assert bindings == [(owner.pk, None, True, False), (None, policy.pk, True, False)]
        ctx = dict(oauth_grant_type="authorization_code", oauth_code_challenge_method="S256",
                   oauth_code_challenge="A" * 43, oauth_redirect_uri=CALLBACK, oauth_max_age=60, oauth_scopes=SCOPES)
        assert policy_result(app, owner, **ctx)
        assert policy_result(app, owner, **(ctx | {"oauth_max_age": 0, "oauth_scopes": {"openid", SCOPE}}))
        for change in ({"oauth_code_challenge": None}, {"oauth_code_challenge_method": "plain"},
                       {"oauth_redirect_uri": "http://127.0.0.1:8767/callback"}, {"oauth_scopes": {"openid"}},
                       {"oauth_max_age": None}, {"oauth_max_age": 61}):
            assert not policy_result(app, owner, **(ctx | change))
        others = list(User.objects.filter(is_active=True).exclude(pk=owner.pk))
        assert others and not any(policy_result(app, user, **ctx) for user in others)
    print("COMFY_OIDC_RESULT " + json.dumps({"owner_sub": str(owner.uuid), "other_active_users_denied": len(others),
        "owner_and_s256_policy_verified": True, "client_id": CLIENT, "callback": CALLBACK,
        "access": provider.access_token_validity, "refresh": provider.refresh_token_validity, "rotation": "every refresh"}))


main()

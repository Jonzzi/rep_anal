"""
llm_profiles.py — профили параметров LLM по видам задач (этап P2 + правка области).

Профиль задаёт бюджет выхода, температуру и режим размышления. Применяется
обёрткой вокруг httpx-клиента: llm.py не изменяется, поведение детектора
деградации и повторов сохраняется.

Порядок обёрток: httpx → телеметрия → профили. Профиль подменяет параметры
первым, телеметрия записывает уже фактические значения.

Обоснование профилей — измерения этапов L0/L1 и опроса сервера (P1):
  structured — ответ 18–700 токенов; размышление даёт 82× расход на простой
               задаче и 100% пустых обрезок плана при бюджете 1536;
  prose      — использование бюджета 8–14%; размышление даёт −21% текста
               при 11-кратном времени;
  synthesis  — синтез по готовым выжимкам, польза размышления не измерена;
  analysis   — потребность ≈3900 токенов размышления; при бюджете 12000
               генерация не растягивается; контекст сервера 172288 позволяет.

ДВЕ ОБЛАСТИ ПРИНУДИТЕЛЬНОГО ПРОФИЛЯ (исправление утечки):
  override      — уровень ПРОГОНА (--llm-profile). Липкий: действует до конца
                  прогона, clear_role() его НЕ сбрасывает. Иначе флаг пользователя
                  терялся бы после первой секции, поскольку билдер вызывает
                  clear_role() в finally после каждого вызова.
  call_override — уровень ВЫЗОВА (ступень лестницы повторов). Одноразовый:
                  сбрасывается в clear_role(). Иначе профиль восстановления
                  протекал бы на все последующие секции сборки, подменяя их
                  бюджет и политику ролей молча.

Приоритет разрешения:
  call_override → override → явный аргумент → политика роли → умолчание продукта
  → умолчание по виду вызова → prose.

Политика роли неотключаема моделью: значение llm_profile читается из RolePolicy,
из JSON планировщика не берётся.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console

console = Console()

CHARS_PER_TOKEN = 3.0
DEFAULT_RESERVE = 512
MIN_CLAMPED_BUDGET = 64

DEFAULT_PROFILES: Dict[str, Dict[str, Any]] = {
    "structured": {"max_tokens": 2048, "temperature": 0.15, "thinking": False,
                   "description": "Выбор инструмента, JSON-план, карта подсистем"},
    "prose": {"max_tokens": 6144, "temperature": 0.25, "thinking": False,
              "description": "Описательные секции документации"},
    "synthesis": {"max_tokens": 4096, "temperature": 0.3, "thinking": False,
                  "description": "Общая оценка и рекомендации по готовым выжимкам"},
    "analysis": {"max_tokens": 12000, "temperature": 0.6, "thinking": True,
                 "description": "Разбор проблем: требует размышления и большого бюджета"},
}

KIND_DEFAULT_PROFILE = {
    "tool_call": "structured",
    "plan": "structured",
    "subsystems": "structured",
    "section": "prose",
}


# ── модель профиля ───────────────────────────────────────────

@dataclass
class LLMProfile:
    name: str
    max_tokens: int
    temperature: float
    thinking: bool = False
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    description: str = ""
    recovery_profile: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, name: str, d: Dict[str, Any]) -> "LLMProfile":
        return cls(
            name=name,
            max_tokens=int(d.get("max_tokens", 2048)),
            temperature=float(d.get("temperature", 0.2)),
            thinking=bool(d.get("thinking", False)),
            top_p=(float(d["top_p"]) if d.get("top_p") is not None else None),
            top_k=(int(d["top_k"]) if d.get("top_k") is not None else None),
            description=str(d.get("description", "")),
            recovery_profile=d.get("recovery_profile"),
        )


class ProfileError(Exception):
    """Ошибка конфигурации или разрешения профиля."""


def load_llm_profiles(config: Dict[str, Any]) -> Dict[str, LLMProfile]:
    """
    Профили параметров LLM из llm.profiles; при отсутствии — встроенный набор.
    Имя отличается от profiles.load_profiles (профили продуктов), чтобы
    исключить столкновение импортов в оркестраторе.
    """
    llm_cfg = config.get("llm", {}) or {}
    raw = llm_cfg.get("profiles")
    if not isinstance(raw, dict) or not raw:
        raw = DEFAULT_PROFILES
    out: Dict[str, LLMProfile] = {}
    for name, spec in raw.items():
        if not isinstance(spec, dict):
            raise ProfileError(f"Профиль '{name}' должен быть словарём параметров")
        p = LLMProfile.from_dict(str(name), spec)
        if p.max_tokens <= 0:
            raise ProfileError(f"Профиль '{name}': max_tokens должен быть положительным")
        if not 0.0 <= p.temperature <= 2.0:
            raise ProfileError(f"Профиль '{name}': temperature вне диапазона 0..2")
        if p.top_p is not None and not 0.0 < p.top_p <= 1.0:
            raise ProfileError(f"Профиль '{name}': top_p вне диапазона (0..1]")
        if p.top_k is not None and p.top_k <= 0:
            raise ProfileError(f"Профиль '{name}': top_k должен быть положительным")
        out[p.name] = p

    # Проверка ссылок recovery_profile
    for name, p in out.items():
        if p.recovery_profile and p.recovery_profile not in out:
            raise ProfileError(
                f"Профиль '{name}': recovery_profile='{p.recovery_profile}' "
                f"не объявлен в llm.profiles")

    return out


def validate_profile_refs(products: Dict[str, Any],
                          llm_profiles: Dict[str, LLMProfile]) -> List[str]:
    """
    Проверяет ссылки на профили LLM в продуктах и ролях.
    Источник — объекты ProductProfile/RolePolicy, а не сырой YAML:
    назначения читаются из тех же полей, которые применяет резолвер.
    """
    errors: List[str] = []
    for key, p in (products or {}).items():
        for field in ("plan_profile", "default_section_profile"):
            name = getattr(p, field, None)
            if name and name not in llm_profiles:
                errors.append(f"Продукт '{key}': {field}='{name}' "
                              f"не объявлен в llm.profiles")
        roles = getattr(p, "roles", {}) or {}
        for role, pol in roles.items():
            name = getattr(pol, "llm_profile", None)
            if name and name not in llm_profiles:
                errors.append(f"Продукт '{key}', роль '{role}': "
                              f"llm_profile='{name}' не объявлен в llm.profiles")
    return errors


# ── бюджет и применение параметров ───────────────────────────

def estimate_prompt_tokens(payload: Dict[str, Any],
                           chars_per_token: float = CHARS_PER_TOKEN) -> int:
    total = 0
    for m in payload.get("messages") or []:
        total += len(str(m.get("content") or ""))
    return int(total / chars_per_token) + 16


def clamp_budget(profile: LLMProfile, payload: Dict[str, Any],
                 n_ctx: Optional[int], reserve: int) -> Tuple[int, bool]:
    """Ограничивает бюджет свободным контекстом. Возвращает (бюджет, ограничено)."""
    if not n_ctx or n_ctx <= 0:
        return profile.max_tokens, False
    used = estimate_prompt_tokens(payload)
    free = n_ctx - used - reserve
    if free <= 0:
        return max(MIN_CLAMPED_BUDGET, profile.max_tokens // 8), True
    if profile.max_tokens > free:
        return max(MIN_CLAMPED_BUDGET, free), True
    return profile.max_tokens, False


def apply_profile(payload: Dict[str, Any], profile: LLMProfile,
                  n_ctx: Optional[int] = None,
                  reserve: int = DEFAULT_RESERVE) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Подменяет параметры запроса согласно профилю. Исходный словарь не меняется.
    Размышление задаётся ЯВНО в каждом запросе — чтобы не зависеть от умолчаний
    шаблона чата на сервере.
    """
    budget, clamped = clamp_budget(profile, payload, n_ctx, reserve)
    out = dict(payload)
    out["max_tokens"] = budget
    out["temperature"] = profile.temperature
    if profile.top_p is not None:
        out["top_p"] = profile.top_p
    if profile.top_k is not None:
        out["top_k"] = profile.top_k

    kwargs = dict(out.get("chat_template_kwargs") or {})
    kwargs["enable_thinking"] = profile.thinking
    out["chat_template_kwargs"] = kwargs

    info = {"profile": profile.name, "thinking": profile.thinking,
            "max_tokens": budget, "temperature": profile.temperature,
            "clamped": clamped, "requested_max_tokens": profile.max_tokens,
            "prompt_estimate": estimate_prompt_tokens(payload)}
    return out, info


# ── разрешение профиля ───────────────────────────────────────

class ProfileResolver:
    """
    Приоритет: call_override → override → явный вызова → политика роли
    → умолчание продукта → умолчание по виду вызова → prose.
    """

    def __init__(self, config: Dict[str, Any],
                 profiles: Optional[Dict[str, LLMProfile]] = None):
        self.profiles = profiles or load_llm_profiles(config)
        llm_cfg = config.get("llm", {}) or {}
        n_ctx = llm_cfg.get("n_ctx")
        self.n_ctx = int(n_ctx) if n_ctx else None
        self.reserve = int(llm_cfg.get("reserve_tokens", DEFAULT_RESERVE))
        self.enabled = bool(llm_cfg.get("profiles_enabled", True))
        self.verbose = bool(llm_cfg.get("profiles_verbose", False))
        self.products: Dict[str, Any] = config.get("products", {}) or {}

        self._explicit: Optional[str] = None
        self._override: Optional[str] = None          # уровень прогона, липкий
        self._call_override: Optional[str] = None     # уровень вызова, одноразовый
        self._role: Optional[str] = None
        self._product: Optional[str] = None

        self.last_info: Dict[str, Any] = {}
        self.applied = 0
        self.clamped_count = 0
        self.by_profile: Dict[str, int] = {}

        self._inner: Any = None
        self._target: Any = None

    # ── привязка объектов профилей продуктов ─────────────────

    def bind_products(self, products: Dict[str, Any]) -> None:
        """
        Подключает загруженные профили продуктов. Оркестратор вызывает это
        после load_profiles: в config.yaml назначений может не быть, они
        живут в profiles.yaml.
        """
        self.products = products or {}

    # ── контекст вызова ──────────────────────────────────────

    def set_context(self, product: Optional[str] = None,
                    role: Optional[str] = None,
                    profile: Optional[str] = None,
                    override: Optional[str] = None,
                    call_override: Optional[str] = None) -> None:
        """
        product       — ключ продукта (запоминается, если передан)
        role          — роль текущей секции (сбрасывается передачей None)
        profile       — явное указание профиля для вызова
        override      — принудительный профиль УРОВНЯ ПРОГОНА (--llm-profile);
                        липкий, переживает clear_role()
        call_override — принудительный профиль УРОВНЯ ВЫЗОВА (ступень лестницы);
                        одноразовый, сбрасывается в clear_role()
        """
        if product is not None:
            self._product = product
        self._role = role
        self._explicit = profile
        if override is not None:
            self._override = override
        if call_override is not None:
            self._call_override = call_override

    def clear_role(self) -> None:
        """
        Сбрасывает всё, что относится к одному вызову: роль, явный профиль
        и одноразовое принуждение. Принуждение уровня прогона сохраняется —
        иначе --llm-profile терялся бы после первой секции.
        """
        self._role = None
        self._explicit = None
        self._call_override = None

    def clear_override(self) -> None:
        """Явный сброс принудительного профиля уровня прогона."""
        self._override = None

    def clear_call_override(self) -> None:
        """Явный сброс одноразового принуждения (обычно через clear_role)."""
        self._call_override = None

    @property
    def current_product(self) -> Optional[str]:
        return self._product

    @property
    def current_role(self) -> Optional[str]:
        return self._role

    @property
    def run_override(self) -> Optional[str]:
        return self._override

    @property
    def call_override(self) -> Optional[str]:
        return self._call_override

    def forced_scope(self) -> str:
        """Чем вызвано принуждение: 'call', 'run' или '' (нет принуждения)."""
        if self._call_override:
            return "call"
        if self._override:
            return "run"
        return ""

    # ── доступ к назначениям ─────────────────────────────────

    def _product_field(self, field: str) -> Optional[str]:
        p = self.products.get(self._product or "")
        if p is None:
            return None
        if isinstance(p, dict):
            return p.get(field)
        return getattr(p, field, None)

    def _role_policy_profile(self) -> Optional[str]:
        p = self.products.get(self._product or "")
        if p is None:
            return None
        roles = p.get("roles", {}) if isinstance(p, dict) else getattr(p, "roles", {})
        pol = (roles or {}).get(self._role or "")
        if pol is None:
            return None
        if isinstance(pol, dict):
            return pol.get("llm_profile")
        return getattr(pol, "llm_profile", None)

    def resolve(self, kind: str) -> LLMProfile:
        if self._call_override:
            name = self._call_override
        elif self._override:
            name = self._override
        elif self._explicit:
            name = self._explicit
        else:
            name = self._role_policy_profile()
            if not name and kind == "section":
                name = self._product_field("default_section_profile")
            if not name and kind in ("plan", "subsystems"):
                name = self._product_field("plan_profile")
            if not name:
                name = KIND_DEFAULT_PROFILE.get(kind)
            if not name:
                name = "prose"
        profile = self.profiles.get(name)
        if profile is None:
            raise ProfileError(
                f"Профиль '{name}' не объявлен. "
                f"Доступны: {', '.join(sorted(self.profiles))}")
        return profile

    def resolve_recovery_profile(self, profile: LLMProfile) -> Optional[LLMProfile]:
        """
        Возвращает профиль восстановления, если он задан и существует.
        Используется ступенью thinking_off для выключения размышления
        с сохранением бюджета и температуры.
        """
        if not profile.recovery_profile:
            return None
        return self.profiles.get(profile.recovery_profile)

    # ── применение ───────────────────────────────────────────

    def prepare(self, payload: Dict[str, Any], kind: str
                ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        profile = self.resolve(kind)
        out, info = apply_profile(payload, profile, self.n_ctx, self.reserve)
        info["kind"] = kind
        info["role"] = self._role
        info["product"] = self._product
        scope = self.forced_scope()
        info["forced"] = bool(scope)
        info["forced_scope"] = scope
        self.last_info = info
        self.applied += 1
        self.by_profile[profile.name] = self.by_profile.get(profile.name, 0) + 1
        if info["clamped"]:
            self.clamped_count += 1
            console.print(
                f"⚠ Бюджет ограничен контекстом: {profile.name} "
                f"{profile.max_tokens} → {info['max_tokens']} токенов "
                f"(вход≈{info['prompt_estimate']}, n_ctx={self.n_ctx})",
                style="yellow", markup=False)
        elif self.verbose:
            note = f", принуждение={scope}" if scope else ""
            console.print(
                f"· профиль {profile.name} [{kind}]: {info['max_tokens']} ток., "
                f"t={info['temperature']}, "
                f"размышление={'вкл' if info['thinking'] else 'выкл'}{note}",
                style="dim", markup=False)
        return out, info

    def summary(self) -> Dict[str, Any]:
        return {"applied": self.applied, "clamped": self.clamped_count,
                "by_profile": dict(self.by_profile), "n_ctx": self.n_ctx,
                "reserve": self.reserve, "enabled": self.enabled,
                "run_override": self._override}


# ── обёртка httpx ────────────────────────────────────────────

class _ProfileStreamContext:
    def __init__(self, inner: Any, resolver: ProfileResolver, kind_getter,
                 method: str, url: str, kwargs: Dict[str, Any]):
        self._inner = inner
        self._resolver = resolver
        self._kind_getter = kind_getter
        self._method = method
        self._url = url
        self._kwargs = kwargs
        self._cm = None

    async def __aenter__(self):
        payload = self._kwargs.get("json")
        kwargs = self._kwargs
        if isinstance(payload, dict) and "messages" in payload:
            new_payload, _ = self._resolver.prepare(payload, self._kind_getter())
            kwargs = {**self._kwargs, "json": new_payload}
        self._cm = self._inner.stream(self._method, self._url, **kwargs)
        return await self._cm.__aenter__()

    async def __aexit__(self, exc_type, exc, tb):
        return await self._cm.__aexit__(exc_type, exc, tb)


class _ProfileClientProxy:
    """Подменяет параметры генерации; всё остальное делегирует без изменений."""

    def __init__(self, inner: Any, resolver: ProfileResolver, kind_getter):
        self._inner = inner
        self._resolver = resolver
        self._kind_getter = kind_getter

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def stream(self, method: str, url: str, **kwargs):
        return _ProfileStreamContext(self._inner, self._resolver,
                                     self._kind_getter, method, url, kwargs)

    async def post(self, url: str, **kwargs):
        payload = kwargs.get("json")
        if isinstance(payload, dict) and "messages" in payload:
            payload, _ = self._resolver.prepare(payload, self._kind_getter())
            kwargs = {**kwargs, "json": payload}
        return await self._inner.post(url, **kwargs)

    async def get(self, url: str, **kwargs):
        return await self._inner.get(url, **kwargs)

    async def aclose(self):
        return await self._inner.aclose()


# ── публичные точки входа ────────────────────────────────────

def install_profiles(llm_client: Any, config: Dict[str, Any],
                     telemetry: Any = None,
                     products: Optional[Dict[str, Any]] = None) -> ProfileResolver:
    """
    Ставит обёртку профилей поверх текущего клиента LLMClient.
    Если передана телеметрия, её явная метка вида вызова используется для
    разрешения профиля; иначе применяется умолчание для секций.
    При profiles_enabled=false обёртка не ставится, параметры остаются исходными.
    """
    resolver = ProfileResolver(config)
    if products:
        resolver.bind_products(products)
    if not resolver.enabled:
        return resolver
    inner = getattr(llm_client, "_client", None)
    if inner is None:
        return resolver

    def kind_getter() -> str:
        kind = getattr(telemetry, "current_kind", None) if telemetry else None
        return kind or "section"

    llm_client._client = _ProfileClientProxy(inner, resolver, kind_getter)
    resolver._inner = inner
    resolver._target = llm_client
    return resolver


def restore_profiles(resolver: ProfileResolver) -> None:
    """Снимает обёртку, возвращая исходный httpx-клиент."""
    if resolver is None:
        return
    inner = getattr(resolver, "_inner", None)
    target = getattr(resolver, "_target", None)
    if inner is not None and target is not None:
        target._client = inner
        resolver._inner = None
        resolver._target = None

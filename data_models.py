from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict

from pydantic import BaseModel, Field, validator


class LithologyType(str, Enum):
    SANDSTONE = "Песчаник"
    LIMESTONE = "Известняк"
    DOLOMITE = "Доломит"
    SHALE = "Глинистая порода"
    CLAY = "Глина"
    SILTSTONE = "Алевролит"
    MARL = "Мергель"
    ANHYDRITE = "Ангидрит"
    SALT = "Соль"
    CONGLOMERATE = "Конгломерат"
    COAL = "Уголь"
    OTHER = "Другое"


class RiskType(str, Enum):
    CAVING = "Осыпание"
    LOSS = "Поглощение"
    WATER = "Водопроявление"
    STUCK = "Застревание"
    HIGH_TEMP = "Высокая температура"
    HIGH_PRESSURE = "Высокое давление"
    H2S = "H2S"
    NONE = "Нет"


class GISMethod(str, Enum):
    GK = "ГК"  # Гамма-каротаж
    NGK = "НГК"  # Нейтронный гамма-каротаж
    BK = "БК"  # Боковой каротаж
    IK = "ИК"  # Индукционный каротаж
    PS = "ПС"  # Потенциал самопроизвольной поляризации
    KC = "КС"  # Кавернометрия
    DS = "ДС"  # Акустический каротаж (условно)
    YAMK = "ЯМК"  # Ядерно-магнитный каротаж
    INCLINO = "Инклинометрия"
    CEMENT = "Цементометрия"


class GeologicalLayer(BaseModel):
    index: Optional[str] = Field(default=None, description="Стратиграфический индекс")
    name: Optional[str] = Field(default=None, description="Наименование горизонта")
    top_md: Optional[float] = Field(default=None, description="Верх по стволу, м")
    bottom_md: Optional[float] = Field(default=None, description="Низ по стволу, м")
    lithology: List[LithologyType] = Field(default_factory=list)

    @property
    def thickness(self) -> Optional[float]:
        if self.top_md is None or self.bottom_md is None:
            return None
        return max(0.0, self.bottom_md - self.top_md)


class GISInterval(BaseModel):
    top_md: float = Field(..., description="Верх интервала по стволу, м")
    bottom_md: float = Field(..., description="Низ интервала по стволу, м")
    lithology: List[LithologyType] = Field(default_factory=list, description="Преобладающая литология")
    risks: List[RiskType] = Field(default_factory=list, description="Список рисков")
    is_productive: bool = Field(default=False, description="Продуктивность интервала")
    recommended_methods: List[GISMethod] = Field(default_factory=list, description="Реком. методы")
    column_type: Optional[str] = Field(default=None, description="Тип колонны/секции")
    notes: Optional[str] = Field(default=None, description="Примечания")

    @validator("bottom_md")
    def validate_interval(cls, v: float, values: Dict[str, float]):
        top = values.get("top_md")
        if top is not None and v <= top:
            raise ValueError("bottom_md must be greater than top_md")
        return v

    @property
    def thickness(self) -> float:
        return max(0.0, self.bottom_md - self.top_md)


class Well(BaseModel):
    name: str
    field: Optional[str] = None
    block: Optional[str] = None
    max_temperature_c: Optional[float] = None
    max_pressure_atm: Optional[float] = None
    trajectory_comment: Optional[str] = None
    layers: List[GeologicalLayer] = Field(default_factory=list)
    gis_program: List[GISInterval] = Field(default_factory=list)


class PetrophysicalParameter(str, Enum):
    POROSITY = "Пористость"
    PERMEABILITY = "Проницаемость"
    WATER_SAT = "Водонасыщенность"
    OIL_SAT = "Нефтенасыщенность"
    CLAY_VOLUME = "Содержание глин"
    TOTAL_ORGANIC_CARBON = "Сорг"


__all__ = [
    "LithologyType",
    "RiskType",
    "GISMethod",
    "GeologicalLayer",
    "GISInterval",
    "Well",
    "PetrophysicalParameter",
]


from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import List, Dict, Tuple

import pdfplumber

from data_models import (
    LithologyType,
    GISInterval,
    GeologicalLayer,
    GISMethod,
    RiskType,
)


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class DrillingProgramParser:
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.text = self._extract_text()

    def _extract_text(self) -> str:
        logger.info("Extracting text from PDF: %s", self.pdf_path)
        full_text = ""
        with pdfplumber.open(self.pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                full_text += page_text + "\n"
        logger.info("Extracted %d characters of text", len(full_text))
        return full_text

    def _map_lithology_tokens(self, token_str: str) -> List[LithologyType]:
        tokens = [t.strip().lower() for t in re.split(r"[,;/]", token_str) if t.strip()]
        mapped: List[LithologyType] = []
        for t in tokens:
            if "песчан" in t:
                mapped.append(LithologyType.SANDSTONE)
            elif "известня" in t:
                mapped.append(LithologyType.LIMESTONE)
            elif "доломит" in t:
                mapped.append(LithologyType.DOLOMITE)
            elif "глина" in t or "глинист" in t:
                mapped.append(LithologyType.CLAY)
            elif "алеврол" in t:
                mapped.append(LithologyType.SILTSTONE)
            elif "мерг" in t:
                mapped.append(LithologyType.MARL)
            elif "соль" in t:
                mapped.append(LithologyType.SALT)
            elif "ангидрит" in t:
                mapped.append(LithologyType.ANHYDRITE)
            elif "уголь" in t:
                mapped.append(LithologyType.COAL)
            else:
                mapped.append(LithologyType.OTHER)
        return mapped or [LithologyType.OTHER]

    def parse_stratigraphy(self) -> List[GeologicalLayer]:
        """Находит блок 'Стратиграфический разрез' и извлекает слои.

        Подход: эвристический парсинг строк вида:
        "Q | Четвертичная система | 0.0-10.0 | песчаники, глины"
        """
        logger.info("Parsing stratigraphy block")
        layers: List[GeologicalLayer] = []
        # Находим раздел по ключевым словам
        block_match = re.search(
            r"Стратиграфическ[а-яA-Ya-я\s:]*?(?:\n|\r\n)([\s\S]{2000,5000})\n\s*\S+\s*страница|$",
            self.text,
            re.IGNORECASE,
        )
        block_text = block_match.group(1) if block_match else ""
        if not block_text:
            logger.warning("Stratigraphy block not confidently found; falling back to global search")
            block_text = self.text

        # Регекс для строк слоёв с интервалом глубин
        row_pattern = re.compile(
            r"^(?P<idx>[A-Za-zА-Яа-я0-9]+)\s*[|\-–]?\s*(?P<name>[A-Za-zА-Яа-я\s\-""'().]+?)\s*[|\-–]?\s*(?P<top>\d{1,5}[,.]?\d*)\s*[-–]\s*(?P<bot>\d{1,5}[,.]?\d*)\s*[|\-–]?\s*(?P<litho>.+)$",
            re.MULTILINE,
        )

        for m in row_pattern.finditer(block_text):
            try:
                top = float(m.group("top").replace(",", "."))
                bot = float(m.group("bot").replace(",", "."))
                lithos = self._map_lithology_tokens(m.group("litho"))
                layer = GeologicalLayer(
                    index=m.group("idx").strip(),
                    name=m.group("name").strip(),
                    top_md=top,
                    bottom_md=bot,
                    lithology=lithos,
                )
                layers.append(layer)
            except Exception as exc:
                logger.error("Failed to parse stratigraphy row: %s", m.group(0))
                logger.exception(exc)

        logger.info("Parsed %d stratigraphic layers", len(layers))
        return layers

    def _map_methods_tokens(self, token_str: str) -> List[GISMethod]:
        tokens = [t.strip().upper() for t in re.split(r"[,;/\s]", token_str) if t.strip()]
        mapping: Dict[str, GISMethod] = {
            "ГК": GISMethod.GK,
            "ГАММА": GISMethod.GK,
            "НГК": GISMethod.NGK,
            "БК": GISMethod.BK,
            "ИК": GISMethod.IK,
            "ПС": GISMethod.PS,
            "КС": GISMethod.KC,
            "ДС": GISMethod.DS,
            "АК": GISMethod.DS,
            "ЯМК": GISMethod.YAMK,
            "ИНКЛИНОМЕТРИЯ": GISMethod.INCLINO,
            "ИНКЛИНО": GISMethod.INCLINO,
            "ЦЕМЕНТОМЕТРИЯ": GISMethod.CEMENT,
        }
        methods: List[GISMethod] = []
        for t in tokens:
            if t in mapping:
                methods.append(mapping[t])
        return list(dict.fromkeys(methods))

    def parse_gis_program(self) -> List[GISInterval]:
        """Эвристически парсит таблицу/раздел о ГИС и возвращает интервалы."""
        logger.info("Parsing GIS program")
        intervals: List[GISInterval] = []

        # Поиск строк с интервалами вида: 0-450 м ... ГК, НГК
        row_pattern = re.compile(
            r"(?P<top>\d{1,5}[,.]?\d*)\s*[-–]\s*(?P<bot>\d{1,5}[,.]?\d*)\s*м?\s*(?:\(|\s)?(?P<notes>[^\n]*)\n?(?P<methods>[^\n]*?(?:ГК|НГК|БК|ИК|ПС|КС|ДС|ЯМК|Инклинометрия|Цементометрия)[^\n]*)",
            re.IGNORECASE,
        )

        # Ограничим поиск разделом с ключевыми словами
        program_match = re.search(
            r"Геофизическ[а-я\s]*исследован[а-я\s]*скважин|ГИС",
            self.text,
            re.IGNORECASE,
        )
        search_text = self.text[program_match.start():] if program_match else self.text

        for m in row_pattern.finditer(search_text):
            try:
                top = float(m.group("top").replace(",", "."))
                bot = float(m.group("bot").replace(",", "."))
                methods = self._map_methods_tokens(m.group("methods"))
                notes = (m.group("notes") or "").strip()
                interval = GISInterval(
                    top_md=top,
                    bottom_md=bot,
                    lithology=[],
                    risks=[],
                    is_productive=False,
                    recommended_methods=methods,
                    notes=notes or None,
                )
                intervals.append(interval)
            except Exception as exc:
                logger.error("Failed to parse GIS row: %s", m.group(0))
                logger.exception(exc)

        logger.info("Parsed %d GIS intervals", len(intervals))
        return intervals


def parse_pdf_to_json(pdf_path: str, out_json_path: str) -> Dict[str, int]:
    parser = DrillingProgramParser(pdf_path)
    layers = parser.parse_stratigraphy()
    intervals = parser.parse_gis_program()

    payload = {
        "layers": [l.dict() for l in layers],
        "gis_intervals": [i.dict() for i in intervals],
    }

    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info("Saved parsed data to %s", out_json_path)
    return {"layers": len(layers), "gis_intervals": len(intervals)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Parse drilling program PDF")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--out", default="data/parsed_intervals.json", help="Output JSON path")
    args = ap.parse_args()

    parse_pdf_to_json(args.pdf, args.out)


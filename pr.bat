"""Визначення 10 варіантів нечітких систем керування (табл. 1 методички ПР3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


@dataclass
class InputSpec:
    key: str
    label: str
    low: float
    high: float
    terms: list[str]
    default: float


@dataclass
class OutputSpec:
    key: str
    label: str
    low: float
    high: float
    terms: list[str]


@dataclass
class VariantSpec:
    number: int
    title: str
    description: str
    goal: str
    inputs: list[InputSpec]
    outputs: list[OutputSpec]
    rules_text: list[str]
    builder: Callable[[], ctrl.ControlSystem]


def _universe(low: float, high: float, step: float = 1.0) -> np.ndarray:
    return np.arange(low, high + step * 0.5, step, dtype=float)


def _trimf3(var: ctrl.Antecedent | ctrl.Consequent, names: tuple[str, str, str], a: float, b: float, c: float) -> None:
    var[names[0]] = fuzz.trimf(var.universe, [a, a, b])
    var[names[1]] = fuzz.trimf(var.universe, [a, b, c])
    var[names[2]] = fuzz.trimf(var.universe, [b, c, c])


def _trimf5(var: ctrl.Antecedent | ctrl.Consequent, names: tuple[str, ...], bounds: tuple[float, float]) -> None:
    lo, hi = bounds
    pts = np.linspace(lo, hi, 7)
    var[names[0]] = fuzz.trimf(var.universe, [pts[0], pts[0], pts[2]])
    var[names[1]] = fuzz.trimf(var.universe, [pts[1], pts[2], pts[3]])
    var[names[2]] = fuzz.trimf(var.universe, [pts[2], pts[3], pts[4]])
    var[names[3]] = fuzz.trimf(var.universe, [pts[3], pts[4], pts[5]])
    var[names[4]] = fuzz.trimf(var.universe, [pts[4], pts[6], pts[6]])


def build_variant_1() -> ctrl.ControlSystem:
    temp = ctrl.Antecedent(_universe(0, 100, 1), "temp")
    valve = ctrl.Consequent(_universe(-90, 90, 1), "valve")
    _trimf3(temp, ("cold", "normal", "hot"), 0, 40, 100)
    _trimf3(valve, ("close", "hold", "open"), -90, 0, 90)
    rules = [
        ctrl.Rule(temp["cold"], valve["open"]),
        ctrl.Rule(temp["normal"], valve["hold"]),
        ctrl.Rule(temp["hot"], valve["close"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_2() -> ctrl.ControlSystem:
    speed = ctrl.Antecedent(_universe(0, 3000, 10), "speed")
    voltage = ctrl.Consequent(_universe(0, 24, 0.1), "voltage")
    names = ("very_low", "low", "medium", "high", "very_high")
    _trimf5(speed, names, (0, 3000))
    _trimf5(voltage, names, (0, 24))
    rules = [
        ctrl.Rule(speed["very_low"], voltage["very_low"]),
        ctrl.Rule(speed["low"], voltage["low"]),
        ctrl.Rule(speed["medium"], voltage["medium"]),
        ctrl.Rule(speed["high"], voltage["high"]),
        ctrl.Rule(speed["very_high"], voltage["very_high"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_3() -> ctrl.ControlSystem:
    temperature = ctrl.Antecedent(_universe(10, 35, 0.5), "temperature")
    age = ctrl.Antecedent(_universe(0, 90, 1), "age")
    valve = ctrl.Consequent(_universe(0, 100, 1), "valve")
    _trimf3(temperature, ("low", "comfort", "high"), 10, 22, 35)
    age["child"] = fuzz.trimf(age.universe, [0, 0, 18])
    age["young"] = fuzz.trimf(age.universe, [10, 30, 45])
    age["adult"] = fuzz.trimf(age.universe, [30, 50, 65])
    age["senior"] = fuzz.trimf(age.universe, [55, 75, 90])
    age["elderly"] = fuzz.trimf(age.universe, [70, 90, 90])
    _trimf3(valve, ("closed", "medium", "open"), 0, 50, 100)
    rules = [
        ctrl.Rule(temperature["low"] & age["child"], valve["open"]),
        ctrl.Rule(temperature["low"] & age["elderly"], valve["open"]),
        ctrl.Rule(temperature["low"] & age["senior"], valve["open"]),
        ctrl.Rule(temperature["comfort"], valve["medium"]),
        ctrl.Rule(temperature["high"], valve["closed"]),
        ctrl.Rule(temperature["low"] & age["adult"], valve["medium"]),
        ctrl.Rule(temperature["low"] & age["young"], valve["medium"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_4() -> ctrl.ControlSystem:
    average = ctrl.Antecedent(_universe(0, 100, 1), "average")
    term_time = ctrl.Antecedent(_universe(0, 30, 0.5), "term_time")
    rank = ctrl.Consequent(_universe(0, 100, 1), "rank")
    _trimf3(average, ("low", "medium", "high"), 0, 60, 100)
    _trimf3(term_time, ("fast", "normal", "slow"), 0, 15, 30)
    _trimf3(rank, ("weak", "average", "excellent"), 0, 50, 100)
    rules = [
        ctrl.Rule(average["high"] & term_time["fast"], rank["excellent"]),
        ctrl.Rule(average["high"] & term_time["normal"], rank["excellent"]),
        ctrl.Rule(average["medium"] & term_time["normal"], rank["average"]),
        ctrl.Rule(average["low"] | term_time["slow"], rank["weak"]),
        ctrl.Rule(average["medium"] & term_time["fast"], rank["excellent"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_5() -> ctrl.ControlSystem:
    credits = ctrl.Antecedent(_universe(0, 10, 0.1), "credits")
    prev = ctrl.Antecedent(_universe(0, 100000, 500), "prev_credit")
    amount = ctrl.Consequent(_universe(0, 500000, 1000), "amount")
    _trimf3(credits, ("few", "medium", "many"), 0, 4, 10)
    _trimf3(prev, ("small", "medium", "large"), 0, 40000, 100000)
    _trimf3(amount, ("small", "medium", "large"), 0, 200000, 500000)
    rules = [
        ctrl.Rule(credits["few"] & prev["small"], amount["small"]),
        ctrl.Rule(credits["medium"] & prev["medium"], amount["medium"]),
        ctrl.Rule(credits["many"] & prev["large"], amount["large"]),
        ctrl.Rule(credits["many"] & prev["small"], amount["medium"]),
        ctrl.Rule(credits["few"] & prev["large"], amount["medium"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_6() -> ctrl.ControlSystem:
    level = ctrl.Antecedent(_universe(0, 100, 1), "level")
    valve = ctrl.Consequent(_universe(0, 100, 1), "valve")
    _trimf3(level, ("low", "medium", "high"), 0, 50, 100)
    _trimf3(valve, ("closed", "medium", "open"), 0, 50, 100)
    rules = [
        ctrl.Rule(level["low"], valve["open"]),
        ctrl.Rule(level["medium"], valve["medium"]),
        ctrl.Rule(level["high"], valve["closed"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_7() -> ctrl.ControlSystem:
    distance = ctrl.Antecedent(_universe(0, 100, 1), "distance")
    position = ctrl.Antecedent(_universe(-1, 1, 0.05), "position")
    steering = ctrl.Consequent(_universe(-45, 45, 1), "steering")
    _trimf3(distance, ("near", "medium", "far"), 0, 40, 100)
    _trimf3(position, ("left", "center", "right"), -1, 0, 1)
    names = ("hard_left", "left", "straight", "right", "hard_right")
    _trimf5(steering, names, (-45, 45))
    rules = [
        ctrl.Rule(distance["near"] & position["left"], steering["hard_right"]),
        ctrl.Rule(distance["near"] & position["right"], steering["hard_left"]),
        ctrl.Rule(distance["near"] & position["center"], steering["straight"]),
        ctrl.Rule(distance["medium"] & position["left"], steering["right"]),
        ctrl.Rule(distance["medium"] & position["right"], steering["left"]),
        ctrl.Rule(distance["far"], steering["straight"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_8() -> ctrl.ControlSystem:
    lost = ctrl.Antecedent(_universe(0, 100, 1), "lost")
    new = ctrl.Antecedent(_universe(0, 100, 1), "new")
    profit = ctrl.Consequent(_universe(0, 100, 1), "profit")
    _trimf3(lost, ("few", "medium", "many"), 0, 40, 100)
    _trimf3(new, ("few", "medium", "many"), 0, 40, 100)
    _trimf3(profit, ("low", "medium", "high"), 0, 50, 100)
    rules = [
        ctrl.Rule(lost["few"] & new["many"], profit["high"]),
        ctrl.Rule(lost["medium"] & new["medium"], profit["medium"]),
        ctrl.Rule(lost["many"] & new["few"], profit["low"]),
        ctrl.Rule(lost["few"] & new["few"], profit["medium"]),
        ctrl.Rule(lost["many"] & new["many"], profit["medium"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_9() -> ctrl.ControlSystem:
    temp = ctrl.Antecedent(_universe(10, 35, 0.5), "temp")
    angle = ctrl.Consequent(_universe(0, 100, 1), "angle")
    _trimf3(temp, ("low", "comfort", "high"), 10, 22, 35)
    _trimf3(angle, ("closed", "medium", "open"), 0, 50, 100)
    rules = [
        ctrl.Rule(temp["low"], angle["open"]),
        ctrl.Rule(temp["comfort"], angle["medium"]),
        ctrl.Rule(temp["high"], angle["closed"]),
    ]
    return ctrl.ControlSystem(rules)


def build_variant_10() -> ctrl.ControlSystem:
    temp = ctrl.Antecedent(_universe(15, 40, 0.5), "temp")
    valve = ctrl.Consequent(_universe(0, 100, 1), "valve")
    _trimf3(temp, ("low", "comfort", "high"), 15, 25, 40)
    _trimf3(valve, ("closed", "medium", "open"), 0, 50, 100)
    rules = [
        ctrl.Rule(temp["high"], valve["open"]),
        ctrl.Rule(temp["comfort"], valve["medium"]),
        ctrl.Rule(temp["low"], valve["closed"]),
    ]
    return ctrl.ControlSystem(rules)


VARIANTS: dict[int, VariantSpec] = {
    1: VariantSpec(
        1,
        "Керування душем",
        "Система регулює температуру води в душі, змінюючи кут повороту крана гарячої води.",
        "Підтримувати комфортну температуру води, реагуючи на відхилення від норми.",
        [InputSpec("temp", "Температура води, °C", 0, 100, ["cold", "normal", "hot"], 35)],
        [OutputSpec("valve", "Кут повороту крану, °", -90, 90, ["close", "hold", "open"])],
        [
            "Якщо температура холодна — відкрити кран (open).",
            "Якщо температура нормальна — утримувати (hold).",
            "Якщо температура гаряча — закрити кран (close).",
        ],
        build_variant_1,
    ),
    2: VariantSpec(
        2,
        "Керування електродвигуном",
        "Нечіткий регулятор узгоджує швидкість обертання двигуна з поданою напругою.",
        "Забезпечити відповідність напруги заданій швидкості обертання.",
        [InputSpec("speed", "Швидкість обертання, об/хв", 0, 3000, ["very_low", "low", "medium", "high", "very_high"], 1500)],
        [OutputSpec("voltage", "Напруга, В", 0, 24, ["very_low", "low", "medium", "high", "very_high"])],
        [
            "Дуже низька швидкість → дуже низька напруга.",
            "Низька → низька; середня → середня; висока → висока; дуже висока → дуже висока.",
        ],
        build_variant_2,
    ),
    3: VariantSpec(
        3,
        "Керування системою опалення",
        "Регулювання клапана опалення з урахуванням температури приміщення та віку людини.",
        "Підтримувати комфортну температуру з урахуванням віку мешканця.",
        [
            InputSpec("temperature", "Температура, °C", 10, 35, ["low", "comfort", "high"], 18),
            InputSpec("age", "Вік людини, років", 0, 90, ["child", "young", "adult", "senior", "elderly"], 30),
        ],
        [OutputSpec("valve", "Клапан, %", 0, 100, ["closed", "medium", "open"])],
        [
            "Низька температура + дитина/літня людина → відкрити клапан.",
            "Комфортна температура → середнє положення клапана.",
            "Висока температура → закрити клапан.",
        ],
        build_variant_3,
    ),
    4: VariantSpec(
        4,
        "Визначення рангу студента",
        "Оцінка рангу студента за середньою успішністю та терміном виконання завдань.",
        "Класифікувати студента за рівнем успішності.",
        [
            InputSpec("average", "Середня успішність, бали", 0, 100, ["low", "medium", "high"], 75),
            InputSpec("term_time", "Термін виконання, дні", 0, 30, ["fast", "normal", "slow"], 10),
        ],
        [OutputSpec("rank", "Ранг, бали", 0, 100, ["weak", "average", "excellent"])],
        [
            "Висока успішність і швидке/нормальне виконання → відмінний ранг.",
            "Середня успішність → середній ранг.",
            "Низька успішність або повільне виконання → слабкий ранг.",
        ],
        build_variant_4,
    ),
    5: VariantSpec(
        5,
        "Визначення суми кредиту",
        "Розрахунок суми кредиту за кількістю наданих кредитів і розміром попередніх.",
        "Визначити рекомендовану суму нового кредиту.",
        [
            InputSpec("credits", "Кількість кредитів", 0, 10, ["few", "medium", "many"], 3),
            InputSpec("prev_credit", "Попередні кредити, грн", 0, 100000, ["small", "medium", "large"], 25000),
        ],
        [OutputSpec("amount", "Сума кредиту, грн", 0, 500000, ["small", "medium", "large"])],
        [
            "Мало кредитів і малі попередні → мала сума.",
            "Середні показники → середня сума.",
            "Багато кредитів і великі попередні → велика сума.",
        ],
        build_variant_5,
    ),
    6: VariantSpec(
        6,
        "Керування клапаном для води",
        "Регулювання подачі води за рівнем у резервуарі.",
        "Підтримувати оптимальний рівень води.",
        [InputSpec("level", "Рівень води, %", 0, 100, ["low", "medium", "high"], 30)],
        [OutputSpec("valve", "Клапан, %", 0, 100, ["closed", "medium", "open"])],
        [
            "Низький рівень → відкрити клапан.",
            "Середній → частково відкритий.",
            "Високий → закрити клапан.",
        ],
        build_variant_6,
    ),
    7: VariantSpec(
        7,
        "Керування кермом автомобіля",
        "Уникнення перешкоди: кут повороту керма залежить від відстані та положення перешкоди.",
        "Безпечно об'їхати перешкоду.",
        [
            InputSpec("distance", "Відстань, м", 0, 100, ["near", "medium", "far"], 25),
            InputSpec("position", "Положення перешкоди (-1…1)", -1, 1, ["left", "center", "right"], -0.3),
        ],
        [OutputSpec("steering", "Поворот керма, °", -45, 45, ["hard_left", "left", "straight", "right", "hard_right"])],
        [
            "Близько + зліва → різко вправо; близько + справа → різко вліво.",
            "Середня відстань → помірний поворот.",
            "Далеко → прямо.",
        ],
        build_variant_7,
    ),
    8: VariantSpec(
        8,
        "Конкурентоздатність",
        "Оцінка прибутку за динамікою втрачених і нових клієнтів.",
        "Прогнозувати рівень прибутку компанії.",
        [
            InputSpec("lost", "Втрачені клієнти, %", 0, 100, ["few", "medium", "many"], 20),
            InputSpec("new", "Нові клієнти, %", 0, 100, ["few", "medium", "many"], 60),
        ],
        [OutputSpec("profit", "Прибуток, ум. од.", 0, 100, ["low", "medium", "high"])],
        [
            "Мало втрат і багато нових → високий прибуток.",
            "Середні показники → середній прибуток.",
            "Багато втрат і мало нових → низький прибуток.",
        ],
        build_variant_8,
    ),
    9: VariantSpec(
        9,
        "Керування опаленням",
        "Регулювання кута повороту крану радіатора за температурою.",
        "Підтримувати комфортну температуру в приміщенні.",
        [InputSpec("temp", "Температура, °C", 10, 35, ["low", "comfort", "high"], 17)],
        [OutputSpec("angle", "Кут повороту крану, %", 0, 100, ["closed", "medium", "open"])],
        [
            "Низька температура → відкрити кран.",
            "Комфорт → середнє положення.",
            "Висока → закрити.",
        ],
        build_variant_9,
    ),
    10: VariantSpec(
        10,
        "Керування кондиціонером",
        "Регулювання клапана кондиціонера за температурою приміщення.",
        "Підтримувати комфортну прохолоду.",
        [InputSpec("temp", "Температура, °C", 15, 40, ["low", "comfort", "high"], 28)],
        [OutputSpec("valve", "Клапан, %", 0, 100, ["closed", "medium", "open"])],
        [
            "Висока температура → відкрити клапан (охолодження).",
            "Комфорт → середнє положення.",
            "Низька → закрити.",
        ],
        build_variant_10,
    ),
}


def run_inference(variant: int, inputs: dict[str, float]) -> tuple[dict[str, float], ctrl.ControlSystemSimulation]:
    spec = VARIANTS[variant]
    system = spec.builder()
    sim = ctrl.ControlSystemSimulation(system)
    for key, value in inputs.items():
        sim.input[key] = float(value)
    try:
        sim.compute()
    except ValueError:
        pass
    outputs: dict[str, float] = {}
    for out in spec.outputs:
        try:
            outputs[out.key] = float(sim.output[out.key])
        except (KeyError, ValueError, TypeError):
            outputs[out.key] = (out.low + out.high) / 2.0
    return outputs, sim


def journal_variant(journal_number: int) -> int:
    """Номер варіанту = залишок від ділення номера з журналу на 10 (1…10)."""
    v = journal_number % 10
    return 10 if v == 0 else v

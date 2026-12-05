import yaml
from pathlib import Path

def load_config():
    with open(Path("config.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def test_pilot_price():
    config = load_config()
    pilot_price = config["pilot_hectares"] * config["price_per_ha_usd"]
    assert pilot_price == 10000, f"Ожидалось 10000, получено {pilot_price}"

def test_supply_at_risk():
    config = load_config()
    # Проверяем формулу: гектары * доля риска * 60 тонн с га
    hectares = 1000
    risk_share = 0.2
    expected_tons = hectares * risk_share * config["beet_yield_tons_per_ha"]
    assert expected_tons == 12000.0

def test_hardware_cost():
    config = load_config()
    total_hardware = config["drones_per_pilot"] * config["drone_parts_usd"]
    assert total_hardware == 2235

if __name__ == "__main__":
    test_pilot_price()
    test_supply_at_risk()
    test_hardware_cost()
    print("✅ Все тесты Tech 3 пройдены успешно!")
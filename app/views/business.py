import streamlit as st
import yaml
import pandas as pd
from pathlib import Path

def load_config():
    config_path = Path("config.yaml")
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {
        "price_per_ha_usd": 5,
        "pilot_hectares": 2000,
        "flagged_share": 0.15,
        "price_per_loan_usd": 20,
        "drones_per_pilot": 3,
        "drone_parts_usd": 745
    }

def load_real_business_data():
    """Загружает реальные данные сравнения или сводки из папки app/data/"""
    data_dir = Path("app/data")
    for filename in ["v2_v3_compare.csv", "e4_summary.csv", "scores.csv"]:
        file_path = data_dir / filename
        if file_path.exists():
            try:
                return pd.read_csv(file_path)
            except Exception:
                pass
    return None

def render():
    config = load_config()
    
    st.title("💼 Бизнес-модель и экономика Kezek v3")
    st.markdown("**Правило:** Мы продаем только тем компаниям, которые теряют свои деньги при провале конкретного фермерского хозяйства (сахарные заводы, банки, хлопковые кластеры)[cite: 1]. Фермеры получают алерты бесплатно[cite: 1].")
    
    # Попытка подгрузить реальный файл с данными для демонстрации интеграции Tech 2
    real_data = load_real_business_data()
    if real_data is not None and not real_data.empty:
        with st.expander("📈 Сводные данные Tech 2 / Экономика (интегрировано из app/data/)"):
            st.dataframe(real_data.head(5), use_container_width=True)

    st.divider()
    
    # Блок 1: Интерактивный калькулятор пилота
    st.subheader("📊 Расчет пилотного сезона (сахарный завод)")
    
    col_slider, col_metrics = st.columns([1, 2])
    
    with col_slider:
        pilot_ha = st.slider(
            "Площадь пилота (гектаров)", 
            min_value=500, 
            max_value=15000, 
            value=int(config.get("pilot_hectares", 2000)), 
            step=500,
            help="По умолчанию: 2,000 га (assumption)"
        )
        price_ha = config.get("price_per_ha_usd", 5)
        st.caption(f"Цена за сезон: **${price_ha} / га** (дроны включены, assumption)[cite: 1]")
        st.caption("Затраты Kezek на логистику: **$0** (летают штатные агрономы завода в рамках плановых объездов)[cite: 1].")

    with col_metrics:
        pilot_revenue = pilot_ha * price_ha
        drones_count = config.get("drones_per_pilot", 3)
        drone_unit_cost = config.get("drone_parts_usd", 745)
        hardware_cost = drones_count * drone_unit_cost
        gross_margin = pilot_revenue - hardware_cost
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Выручка пилота", f"${pilot_revenue:,}", delta="1 сезон")
        m2.metric("Себестоимость дронов", f"${hardware_cost:,}", delta=f"{drones_count} шт. по ~${drone_unit_cost} (parts list)", delta_color="off")
        m3.metric("Остаток на обучение и R&D", f"${gross_margin:,}", delta="Разметка 100 полей + сертификация")

    st.divider()
    
    # Блок 2: Лестница масштабирования (Revenue Ladder)
    st.subheader("🚀 Лестница масштабирования (выручка за сезон)")
    
    ladder_data = [
        {
            "Этап": "1. Пилот (1 сахарный завод)",
            "Целевой рынок": "2,000 га контрактной свеклы",
            "Модель цены": f"${price_ha} / га (assumption)",
            "Потенциал выручки": f"${2000 * price_ha:,}",
            "Источник данных": "Внутренняя оценка пилота"
        },
        {
            "Этап": "2. Весь рынок свеклы КР",
            "Целевой рынок": "11,800 га (Каинды-Кант, Кошой)",
            "Модель цены": f"${price_ha} / га",
            "Потенциал выручки": f"${11800 * price_ha:,}",
            "Источник данных": "Cited: Economist.kg (2026)"
        },
        {
            "Этап": "3. Агрокредиты банков КР",
            "Целевой рынок": "10,000 кредитов (Айыл Банк, Элдик Банк)",
            "Модель цены": f"${config.get('price_per_loan_usd', 20)} / кредит (assumption)",
            "Потенциал выручки": f"${10000 * config.get('price_per_loan_usd', 20):,}",
            "Источник данных": "Cited: Economist.kg (10,599 заемщиков)"
        },
        {
            "Этап": "4. Хлопковые кластеры РУз (10% рынка)",
            "Целевой рынок": "101,000 га (из 1.01 млн га)",
            "Модель цены": f"${price_ha} / га",
            "Потенциал выручки": f"${101000 * price_ha:,}",
            "Источник данных": "Cited: ICAC (140+ кластеров)"
        }
    ]
    
    st.table(pd.DataFrame(ladder_data))
    st.info("💡 **Масштаб возможности:** Весь рынок хлопково-текстильных кластеров Узбекистана (1.01 млн га) при ставке $5/га составляет около **$5,050,000 за сезон** (упоминается на питче исключительно как оценка общего объема рынка TAM)[cite: 1].")
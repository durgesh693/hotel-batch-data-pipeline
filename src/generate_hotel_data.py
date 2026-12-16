import os
import json
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from faker import Faker

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
fake = Faker("en_IN")
Faker.seed(SEED)

OUTPUT_DIR = "raw_data"
os.makedirs(f"{OUTPUT_DIR}/daily_bookings", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/api_extracts", exist_ok=True)


def generate_properties():
    """Generates 14 hotel properties located in Guwahati."""
    areas = [
        "GS Road", "Paltan Bazaar", "Beltola", "Six Mile", "Zoo Road",
        "Ganeshguri", "Pan Bazaar", "Uzan Bazaar", "Maligaon", "Khanapara",
        "Chandmari", "Dispur", "Bhangagarh", "Jalukbari"
    ]
    hotel_names = [
        "Brahmaputra Grand", "Kamakhya Residency", "Assam Heritage Inn",
        "Nilachal Suites", "Guwahati Regency", "Kaziranga Gateway",
        "Saraighat Palace", "Umananda Retreat", "Dispur Executive",
        "Pragjyotishpur Stay", "Lachit Continental", "Mayong Boutique",
        "Nameri Comforts", "Silk Route Hotel"
    ]

    properties = []
    for i in range(14):
        properties.append({
            "property_id": f"PROP_{101 + i}",
            "property_name": hotel_names[i],
            "city": "Guwahati",
            "locality": areas[i],
            "star_rating": random.choice([3, 4, 5]),
            "total_rooms": random.randint(35, 120)
        })

    df_prop = pd.DataFrame(properties)
    df_prop.to_csv(f"{OUTPUT_DIR}/properties.csv", index=False)
    print(f"[1/4] Generated {len(df_prop)} properties.")
    return df_prop


def generate_guests(n_unique=70000, duplicate_ratio=0.15):
    """Generates unique guest profiles along with intentional duplicate records."""
    first_names = [fake.first_name() for _ in range(n_unique)]
    last_names = [fake.last_name() for _ in range(n_unique)]
    emails = [
        f"{fn.lower()}.{ln.lower()}{random.randint(1, 999)}@{random.choice(['gmail.com', 'yahoo.in', 'outlook.com'])}"
        for fn, ln in zip(first_names, last_names)
    ]
    phones = [f"+91{random.randint(7000000000, 9999999999)}" for _ in range(n_unique)]
    cities = np.random.choice(
        ["Guwahati", "Kolkata", "Delhi", "Bengaluru", "Mumbai", "Shillong", "Siliguri", "Patna"],
        size=n_unique
    )

    df_guests = pd.DataFrame({
        "source_guest_id": [f"GST_{100000 + i}" for i in range(n_unique)],
        "full_name": [f"{fn} {ln}" for fn, ln in zip(first_names, last_names)],
        "email": emails,
        "phone": phones,
        "city": cities,
        "created_at": pd.date_range("2024-01-01", periods=n_unique, freq="min").strftime("%Y-%m-%d %H:%M:%S")
    })

    # Inject duplicate guest profiles with casing and whitespace variations
    n_dups = int(n_unique * duplicate_ratio)
    dup_sample = df_guests.sample(n=n_dups, random_state=SEED).copy()
    dup_sample["source_guest_id"] = [f"GST_{200000 + i}" for i in range(n_dups)]
    dup_sample["full_name"] = dup_sample["full_name"].apply(
        lambda x: x.upper() if random.random() > 0.5 else f"  {x} "
    )

    df_all_guests = pd.concat([df_guests, dup_sample], ignore_index=True)
    df_all_guests = df_all_guests.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df_all_guests.to_csv(f"{OUTPUT_DIR}/guests.csv", index=False)
    print(f"[2/4] Generated {len(df_all_guests)} guest rows (including {n_dups} duplicates).")
    return df_all_guests


def generate_daily_bookings(df_prop, df_guests, num_days=30, rows_per_day=12000):
    """Generates 30 daily booking CSV files with INR/USD rates, inconsistent room names, and quarantine edge cases."""
    prop_ids = df_prop["property_id"].values
    guest_ids = df_guests["source_guest_id"].values

    dirty_room_types = [
        "Standard Single", "STD-SGL", "standard_room",
        "Deluxe Double", "DLX-King", "deluxe_ac",
        "Executive Suite", "EXEC_STE", "Suite Room",
        "Family Studio", "FAM-QUAD"
    ]
    channels = ["Direct Web", "MakeMyTrip", "Goibibo", "Booking.com", "Agoda", "Walk-In"]
    statuses = ["CONFIRMED", "CHECKED_OUT", "CANCELLED", "NO_SHOW"]

    start_date = datetime(2026, 11, 1)
    total_bookings = 0

    for day_idx in range(num_days):
        batch_date = start_date + timedelta(days=day_idx)
        batch_str = batch_date.strftime("%Y-%m-%d")

        n = rows_per_day
        selected_props = np.random.choice(prop_ids, size=n)
        selected_guests = np.random.choice(guest_ids, size=n)
        room_types = np.random.choice(dirty_room_types, size=n)
        currencies = np.random.choice(["INR", "USD"], size=n, p=[0.82, 0.18])

        nights = np.random.randint(1, 8, size=n)
        base_inr_rate = np.random.uniform(1800, 12500, size=n).round(2)
        room_rate = np.where(currencies == "INR", base_inr_rate, (base_inr_rate / 84.0).round(2))
        total_amount = (room_rate * nights).round(2)

        checkin_offsets = np.random.randint(-2, 15, size=n)
        check_in_dates = [batch_date + timedelta(days=int(o)) for o in checkin_offsets]
        check_out_dates = [ci + timedelta(days=int(nt)) for ci, nt in zip(check_in_dates, nights)]

        df_day = pd.DataFrame({
            "booking_id": [f"BKG_{batch_date.strftime('%Y%m%d')}_{i:06d}" for i in range(n)],
            "batch_date": batch_str,
            "property_id": selected_props,
            "guest_id": selected_guests,
            "room_type_raw": room_types,
            "booking_channel": np.random.choice(channels, size=n),
            "booking_status": np.random.choice(statuses, size=n, p=[0.45, 0.40, 0.10, 0.05]),
            "check_in_date": [d.strftime("%Y-%m-%d") for d in check_in_dates],
            "check_out_date": [d.strftime("%Y-%m-%d") for d in check_out_dates],
            "nights": nights,
            "currency": currencies,
            "nightly_rate": room_rate,
            "total_amount": total_amount,
            "extracted_at": f"{batch_str} 23:30:00"
        })

        # Inject ~3% invalid records to test quarantine rules
        bad_indices = np.random.choice(df_day.index, size=int(n * 0.03), replace=False)
        q1, q2, q3, q4 = np.array_split(bad_indices, 4)

        df_day.loc[q1, "guest_id"] = np.nan
        df_day.loc[q2, "nightly_rate"] = -450.00
        df_day.loc[q2, "total_amount"] = -900.00
        df_day.loc[q3, "check_out_date"] = "2026-01-01"
        df_day.loc[q4, "property_id"] = "PROP_999"

        # Inject duplicate booking rows for idempotency testing
        dup_bookings = df_day.sample(n=50, random_state=day_idx)
        df_day = pd.concat([df_day, dup_bookings], ignore_index=True)

        file_path = f"{OUTPUT_DIR}/daily_bookings/bookings_{batch_str}.csv"
        df_day.to_csv(file_path, index=False)
        total_bookings += len(df_day)

    print(f"[3/4] Generated {total_bookings} booking rows across {num_days} daily files.")
    return total_bookings


def generate_api_extract(df_prop, df_guests, n_reviews=95000):
    """Generates a mock API JSON extract containing guest reviews and daily USD-to-INR exchange rates."""
    prop_ids = df_prop["property_id"].values
    guest_ids = df_guests["source_guest_id"].values

    comments_pool = [
        "Great hospitality near Brahmaputra river!",
        "Clean rooms and polite staff, good breakfast.",
        "Wi-Fi speed could be better, overall decent stay.",
        "Loved the Assamese thali at the hotel restaurant.",
        "Smooth check-in process and comfortable bed.",
        "A bit noisy due to main road traffic."
    ]

    start_date = datetime(2026, 11, 1)
    fx_rates = []
    for d in range(30):
        dt_str = (start_date + timedelta(days=d)).strftime("%Y-%m-%d")
        fx_rates.append({
            "rate_date": dt_str,
            "from_currency": "USD",
            "to_currency": "INR",
            "exchange_rate": round(random.uniform(83.85, 84.65), 4)
        })

    reviews = []
    rand_props = np.random.choice(prop_ids, size=n_reviews)
    rand_guests = np.random.choice(guest_ids, size=n_reviews)
    rand_ratings = np.random.choice([1, 2, 3, 4, 5], size=n_reviews, p=[0.04, 0.06, 0.15, 0.35, 0.40])
    rand_comments = np.random.choice(comments_pool, size=n_reviews)
    rand_days = np.random.randint(0, 30, size=n_reviews)

    for i in range(n_reviews):
        rev_date = (start_date + timedelta(days=int(rand_days[i]))).strftime("%Y-%m-%d")
        reviews.append({
            "review_id": f"REV_{500000 + i}",
            "property_id": rand_props[i],
            "guest_id": rand_guests[i],
            "rating": int(rand_ratings[i]),
            "comment": rand_comments[i],
            "review_date": rev_date
        })

    payload = {
        "api_version": "v1.2",
        "extracted_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fx_rates": fx_rates,
        "reviews": reviews
    }

    with open(f"{OUTPUT_DIR}/api_extracts/reviews_and_fx.json", "w") as f:
        json.dump(payload, f)

    print(f"[4/4] Generated {n_reviews} API review records and {len(fx_rates)} daily FX rate records.")
    return n_reviews


if __name__ == "__main__":
    print("Starting synthetic data generation for Hotel Batch Data Pipeline...")
    df_prop = generate_properties()
    df_guests = generate_guests(n_unique=70000, duplicate_ratio=0.15)
    b_count = generate_daily_bookings(df_prop, df_guests, num_days=30, rows_per_day=12000)
    r_count = generate_api_extract(df_prop, df_guests, n_reviews=95000)

    total = len(df_prop) + len(df_guests) + b_count + r_count
    print(f"\nDone! Total rows generated across all sources: {total:,}")

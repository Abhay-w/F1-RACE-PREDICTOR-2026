
from jolpica_data import season_results, season_qualifying

YEARS_TO_REFRESH = [2019, 2021, 2023, 2024, 2025]

def main():
    print("Starting historical data refresh")

    for year in YEARS_TO_REFRESH:
        print(f"\nRefreshing {year} results...")
        results = season_results(year, refresh=True)
        print(f"Downloaded {len(results)} result records")

        print(f"Refreshing {year} qualifying...")
        qualifying = season_qualifying(year, refresh=True)
        print(f"Downloaded {len(qualifying)} qualifying records")

    print("\nHistorical data refresh completed.")

if __name__ == "__main__":
    main()

from jolpica_data import (
    fetch_schedule,
    fetch_results,
    fetch_qualifying,
)

YEAR = 2025
ROUND = 1

print("Checking Jolpica API...")

schedule = fetch_schedule(YEAR)
results = fetch_results(YEAR, ROUND)
qualifying = fetch_qualifying(YEAR, ROUND)

print("\nSchedule:")
print(schedule.head())

print("\nRace Results:")
print(results.head())

print("\nQualifying:")
print(qualifying.head())

assert not schedule.empty, "Schedule is empty!"
assert not results.empty, "Race results are empty!"
assert not qualifying.empty, "Qualifying data is empty!"

print("\nSUCCESS: Jolpica data retrieval verified!")

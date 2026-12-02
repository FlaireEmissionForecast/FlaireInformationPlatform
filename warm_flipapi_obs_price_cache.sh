#!/bin/bash

# Refresh the next day's spot price range cache once per day.
# Run after 12:30 UTC (= 14:30 EET/EEST):
# 31 12 * * * /home/ubuntu/FlaireInformationPlatform/warm_flipapi_obs_price_cache.sh >> /var/log/flipapi/flipapi-cache.log 2>&1

local_time=$(date '+%a, %d %b %Y %H:%M UTC%z')

tomorrow=$(TZ=Europe/Helsinki date -d 'tomorrow' '+%Y-%m-%d')

duration=$(
  /usr/bin/curl --fail --silent --show-error \
    --max-time 60 \
    -o /dev/null \
    -w '%{time_total}' \
    "https://flipapi.net/spotprice/range?bidding_zone=FI&date_from=${tomorrow}T00%3A00&date_to=${tomorrow}T23%3A00&tz=Europe%2FHelsinki"
)

status=$?

if [ "$status" -eq 0 ]; then
  echo "The spot price range query done at ${local_time} was successful after ${duration} seconds."
  exit 0
else
  echo "The spot price range query done at ${local_time} failed after ${duration:-unknown} seconds."
  exit "$status"
fi

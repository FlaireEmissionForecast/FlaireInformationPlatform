#!/bin/bash

# Run this request to refresh the spot price API endpoint cache files for example with crontab:
# 31 * * * * /home/ubuntu/FlaireInformationPlatform/warm_flipapi_da_price_cache.sh > /var/log/flipapi/flipapi-cache.log 2>&1

local_time=$(date '+%a, %d %b %Y %H:%M UTC%z')

duration=$(
  /usr/bin/curl --fail --silent --show-error \
    --max-time 60 \
    -o /dev/null \
    -w '%{time_total}' \
    'https://flipapi.net/spotprice/latest?bidding_zone=FI&query_hours=24&tz=Europe%2FHelsinki'
)

status=$?

if [ "$status" -eq 0 ]; then
  echo "The latest spot price query done at ${local_time} was successful after ${duration} seconds."
  exit 0
else
  echo "The latest spot price query done at ${local_time} failed after ${duration:-unknown} seconds."
  exit "$status"
fi

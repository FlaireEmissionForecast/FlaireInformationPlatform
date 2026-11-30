#!/bin/bash
# Run this request to refresh the spot price API endpoint cache files for example with crontab:
# 31 * * * * /home/ubuntu/FlaireInformationPlatform/warm_flipapi_da_price_cache.sh 2>> /var/log/flipapi/flipapi-cache.log


/usr/bin/curl --fail --silent --show-error \
  --max-time 60 \
  -o /dev/null \
  'https://flipapi.net/spotprice/latest?bidding_zone=FI&query_hours=24&tz=Europe%2FHelsinki'


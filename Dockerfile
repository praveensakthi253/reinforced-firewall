# Linux image so the iptables backend can run for real.
#   docker build -t rl-firewall .
#   docker run --rm -p 8501:8501 rl-firewall                          # dashboard + simulated traffic (dry-run)
#   docker run --rm --cap-add NET_ADMIN -p 8501:8501 rl-firewall live-iptables   # enforce real rules
#   docker run --rm --net host --cap-add NET_RAW --cap-add NET_ADMIN rl-firewall sniff   # real traffic, shadow mode
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends iptables && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
COPY docker-entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["demo"]

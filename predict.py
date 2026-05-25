import argparse

from src.intrusion_pipeline import predict_custom_traffic


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a network connection looks suspicious.")
    parser.add_argument("--duration", type=int, default=0)
    parser.add_argument("--protocol-type", type=str, default="tcp", choices=["tcp", "udp", "icmp"])
    parser.add_argument("--service", type=str, default="http")
    parser.add_argument("--flag", type=str, default="SF")
    parser.add_argument("--src-bytes", type=int, default=300)
    parser.add_argument("--dst-bytes", type=int, default=900)
    parser.add_argument("--failed-logins", type=int, default=0)
    parser.add_argument("--logged-in", type=int, default=1, choices=[0, 1])
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--srv-count", type=int, default=10)
    parser.add_argument("--same-srv-rate", type=float, default=1.0)
    parser.add_argument("--diff-srv-rate", type=float, default=0.0)
    parser.add_argument("--dst-host-srv-count", type=int, default=120)
    args = parser.parse_args()

    result = predict_custom_traffic(
        duration=args.duration,
        protocol_type=args.protocol_type,
        service=args.service,
        flag=args.flag,
        src_bytes=args.src_bytes,
        dst_bytes=args.dst_bytes,
        num_failed_logins=args.failed_logins,
        logged_in=args.logged_in,
        count=args.count,
        srv_count=args.srv_count,
        same_srv_rate=args.same_srv_rate,
        diff_srv_rate=args.diff_srv_rate,
        dst_host_srv_count=args.dst_host_srv_count,
    )

    print(f"Prediction: {result['label']}")
    print(f"Model confidence: {result['confidence']:.2%}")
    print(f"Anomaly score: {result['anomaly_score']}")
    print(f"Anomaly detector: {result['anomaly_flag']}")


if __name__ == "__main__":
    main()


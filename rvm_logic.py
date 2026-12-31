"""Logika pemilahan, perhitungan poin, dan antarmuka perangkat keras Reverse Vending Machine (RVM)."""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from core import describe

LARGE_BOTTLE_CLASSES = {"Bottle_100cl", "Bottle_150cl", "Bottle_200cl"}
SMALL_BOTTLE_CLASSES = {"Bottle_25cl", "Bottle_33cl", "Bottle_50cl"}


@dataclass
class RVMConfig:
    """Konfigurasi aturan klasifikasi dan insentif RVM."""

    confidence_threshold: float = 0.55
    points_small_bottle: int = 10
    points_large_bottle: int = 20
    points_can: int = 15
    bin_capacity: int = 50
    hardware_mode: str = "Simulasi Layar"


@dataclass
class RVMDecision:
    """Hasil keputusan RVM untuk satu objek yang dideteksi."""

    accepted: bool
    status_label: str
    category: str
    detail: str
    raw_class: str
    confidence: float
    points_awarded: int
    bin_key: str
    bin_label: str
    actuator_command: str
    reason: str


@dataclass
class BinState:
    """Status pengisian masing-masing kompartemen penampung RVM."""

    plastic_count: int = 0
    metal_count: int = 0
    rejected_count: int = 0
    total_points: int = 0
    transactions: list[dict[str, Any]] = field(default_factory=list)


def evaluate_item(
    preds: list[tuple[str, float]],
    config: RVMConfig,
) -> RVMDecision:
    """Ubah probabilitas prediksi model menjadi keputusan pemilahan RVM."""
    top_class, top_prob = preds[0]
    group, detail = describe(top_class)

    if top_prob < config.confidence_threshold:
        return RVMDecision(
            accepted=False,
            status_label="DITOLAK",
            category="Tidak yakin",
            detail=f"Kandidat: {group} ({detail})" if detail else f"Kandidat: {group}",
            raw_class=top_class,
            confidence=top_prob,
            points_awarded=0,
            bin_key="rejected",
            bin_label="Jalur Pengembalian",
            actuator_command="GATE_REJECT",
            reason=f"Keyakinan {top_prob:.1%} berada di bawah ambang {config.confidence_threshold:.0%}.",
        )

    if top_class == "Reject":
        return RVMDecision(
            accepted=False,
            status_label="DITOLAK",
            category="Kosong / Non-Kemasan",
            detail="Tidak ada botol atau kaleng terdeteksi",
            raw_class=top_class,
            confidence=top_prob,
            points_awarded=0,
            bin_key="rejected",
            bin_label="Jalur Pengembalian",
            actuator_command="GATE_REJECT",
            reason="Ruang pindai terdeteksi kosong atau berisi objek di luar kategori.",
        )

    if top_class == "Can":
        return RVMDecision(
            accepted=True,
            status_label="DITERIMA",
            category="Kaleng Logam",
            detail="Aluminium / logam",
            raw_class=top_class,
            confidence=top_prob,
            points_awarded=config.points_can,
            bin_key="metal",
            bin_label="Kompartemen Kaleng",
            actuator_command="GATE_METAL",
            reason="Kemasan kaleng valid; arahkan aktuator ke kompartemen logam.",
        )

    if top_class in LARGE_BOTTLE_CLASSES:
        pts = config.points_large_bottle
    elif top_class in SMALL_BOTTLE_CLASSES:
        pts = config.points_small_bottle
    else:
        pts = config.points_small_bottle

    return RVMDecision(
        accepted=True,
        status_label="DITERIMA",
        category="Botol Plastik",
        detail=f"Ukuran {detail}" if detail else "Kemasan botol",
        raw_class=top_class,
        confidence=top_prob,
        points_awarded=pts,
        bin_key="plastic",
        bin_label="Kompartemen Botol",
        actuator_command="GATE_PLASTIC",
        reason=f"Botol ({detail or 'standar'}) valid; arahkan aktuator ke kompartemen plastik.",
    )


class HardwareBridge:
    """Adapter komunikasi antara aplikasi visi komputer dan mikrokontroler RVM.

    Saat pengembangan di tempat magang, implementasikan metode `send_command`
    menggunakan `pyserial` (Arduino/ESP32 via USB), GPIO (Raspberry Pi),
    atau HTTP/MQTT ke kontroler PLC.
    """

    def __init__(self, mode: str = "Simulasi Layar") -> None:
        self.mode = mode

    def build_payload(self, decision: RVMDecision) -> dict[str, Any]:
        """Bangun payload terstruktur yang siap dikirim ke aktuator."""
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "cmd": decision.actuator_command,
            "accepted": decision.accepted,
            "class": decision.raw_class,
            "confidence": round(decision.confidence, 4),
            "points": decision.points_awarded,
            "target_bin": decision.bin_key,
        }

    def send_command(self, decision: RVMDecision) -> tuple[bool, str, dict[str, Any]]:
        """Kirim perintah ke aktuator (mode simulasi atau stub serial/API)."""
        payload = self.build_payload(decision)

        if self.mode == "Stub Serial (COM/USB)":
            # Titik integrasi saat magang:
            # import serial
            # with serial.Serial("COM3", 9600, timeout=1) as ser:
            #     ser.write((json.dumps(payload) + "\n").encode("utf-8"))
            return True, f"[Stub Serial] Siap kirim `{decision.actuator_command}` ke mikrokontroler.", payload

        if self.mode == "Stub Webhook / MQTT":
            # Titik integrasi saat magang:
            # requests.post("http://192.168.1.50/api/gate", json=payload, timeout=2)
            return True, f"[Stub API] Siap kirim `{decision.actuator_command}` ke endpoint kontroler.", payload

        return True, f"[Simulasi] Aktuator menjalankan `{decision.actuator_command}`.", payload


def record_transaction(
    state: BinState,
    decision: RVMDecision,
    source: str,
    bridge: HardwareBridge,
) -> dict[str, Any]:
    """Catat transaksi ke state RVM dan kembalikan entri log terbaru."""
    if decision.bin_key == "plastic":
        state.plastic_count += 1
    elif decision.bin_key == "metal":
        state.metal_count += 1
    else:
        state.rejected_count += 1

    state.total_points += decision.points_awarded
    _, bridge_msg, payload = bridge.send_command(decision)

    entry = {
        "Waktu": datetime.now().strftime("%H:%M:%S"),
        "Sumber": source,
        "Status": decision.status_label,
        "Kategori": decision.category,
        "Detail": decision.detail,
        "Kelas": decision.raw_class,
        "Keyakinan": f"{decision.confidence:.1%}",
        "Kompartemen": decision.bin_label,
        "Perintah": decision.actuator_command,
        "Poin": decision.points_awarded,
        "Keterangan": bridge_msg,
        "_payload": payload,
    }
    state.transactions.insert(0, entry)
    return entry


def config_to_dict(config: RVMConfig) -> dict[str, Any]:
    """Konversi konfigurasi RVM ke dictionary."""
    return asdict(config)


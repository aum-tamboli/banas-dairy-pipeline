# Factory Deployment System Design & Hardware Procurement Plan

**Target Facility:** Banas Dairy — Butter Plant 3 (Banas III), Palanpur, Gujarat (80 MTPD Butter Section, CBMM Lines 1 & 2)  
**Scope:** Production OT/IT integration of the **Real-Time Butter Moisture Predictor & Two-Sided Control Advisor** and **Golden Batch Optimizer** onto the live factory floor.

> [!IMPORTANT]
> **Site Confirmation Prerequisite:** Banas Dairy operates both **Banas III (Palanpur, 80 MTPD butter)** and a newer greenfield unit at **Sanadar (20 TPD butter)**. All tags in this repo (`TT8317.101`, CBMM Line 1 & Line 2) come from **Banas III, Palanpur**. Confirm the target plant on Day 1.

---

## 1. Core Engineering & OT Safety Principles

1. **Strictly Read-Only OT Boundary:** Zero write access to any PLC register, VFD speed setpoint, dosing pump, or pneumatic valve. If the edge IPC loses power or crashes, CBMM Lines 1 & 2 continue uninterrupted.
2. **Zero Live LIMS Dependency:** Live inference uses strictly the 10 upstream `X` tags. Hourly QA lab moisture results sync asynchronously for drift logging and monthly/batch-wise retraining.
3. **Purdue Model L3.5 Dual-NIC Isolation:** `eth0` connects strictly to the read-only **OT / SCADA VLAN** (no default gateway); `eth1` connects to the **Plant IT / Operator Display VLAN**; Linux IP forwarding is disabled (`net.ipv4.ip_forward = 0`).
4. **100% Local Offline Operation:** Inference (`< 5 ms`), 90-day TimescaleDB NVMe buffering, and HTTPS dashboard serving run completely on-premise without cloud/internet dependency.

---

## 2. End-to-End Factory Architecture (Purdue L1 → L4)

```mermaid
flowchart TB
  subgraph L12["Level 1–2: Factory Floor OT (Existing — Untouched Control Loops)"]
    CBMM1["CBMM Line 1 PLC/HMI<br/>(GEA / Siemens S7 / Modicon)<br/>8 Live Upstream Tags"]
    CBMM2["CBMM Line 2 PLC/HMI<br/>(GEA / Siemens S7 / Modicon)<br/>8 Live Upstream Tags"]
    UTIL["Utility / Chilled Water PLC<br/>(TT8317.101 Supply °C)"]
    CRT["CRT Ripening Vats (4 × 40 KL)<br/>Pre-Shift Cream Fat %"]
  end

  subgraph L3["Level 3: Plant SCADA & MIS Layer (Existing)"]
    SCADA["Plant SCADA / OPC UA Server<br/>(WinCC / Ignition / Process-Window)"]
    MIS["Plant MIS Database<br/>(SQL Server / Oracle Historian)"]
  end

  subgraph L35["Level 3.5: Onsite Edge IPC (Dual-NIC Air-Gapped)"]
    direction TB
    NIC0["NIC 1 (eth0 — OT VLAN)<br/>Read-Only Pull Only · No Routing"]
    COLL["Ingestion Service<br/>OPC UA Sub (2s) / SQL Poll (15s)<br/>+ Sanity Bounds & 30s Smoothing"]
    TSDB["Local TimescaleDB (NVMe)<br/>90-Day Rolling Ring Buffer"]
    ML["Inference & Control Engine (FastAPI)<br/>RF / GBT / Ridge / CART (<5 ms)<br/>Two-Sided Advisor (15.81–15.92%)"]
    UI["Local Web / API Server (Nginx)<br/>Live Moisture + Golden Batch UI"]
    NIC1["NIC 2 (eth1 — Plant IT/Display VLAN)<br/>HTTPS Dashboard / OG API Only"]
    NIC0 --> COLL --> TSDB --> ML --> UI --> NIC1
  end

  subgraph L4["Level 4: Operator Floor & QA Lab"]
    HMI1["Line 1 Floor Display (IP65 Touch)"]
    HMI2["Line 2 Floor Display (IP65 Touch)"]
    MGR["Plant Manager / OG Dashboard"]
    LAB["QA Lab Hourly Moisture Log<br/>(Async Sync for Retraining)"]
  end

  CBMM1 & CBMM2 & UTIL --> SCADA
  SCADA --> MIS
  CRT -.-> MIS
  SCADA -- "Read-Only OPC UA (TCP 4840)<br/>[Preferred]" --> NIC0
  MIS -. "Read-Only SQL View (TCP 1433/1521)<br/>[Fallback / Utility Tag]" .-> NIC0
  NIC1 --> HMI1 & HMI2 & MGR
  LAB -. "Offline CSV / SQL Sync<br/>(Weekly / Monthly Retrain)" .-> TSDB
```

---

## 3. Protocol Ingestion Options (Pick Based on Day-1 Site Audit)

| Option | Mechanism | Latency | IT/OT Approval | When to Use |
|---|---|---|---|---|
| **Option A (Preferred)** | Read-Only **OPC UA Client** (`TCP 4840`, `Basic256Sha256` cert auth) | 1–5 s | Medium | Modern Siemens S7-1500 / Ignition / WinCC with active OPC UA Server license |
| **Option B (Fastest)** | Read-Only **MIS SQL / Oracle View Polling** (`TCP 1433 / 1521`) | 10–30 s | Low | All 8 CBMM tags + `TT8317.101` already land in MIS SQL every 10–60 s |
| **Option C (Fallback)** | Isolated **Moxa MGate MB3170** / S7-read gateway | 2–5 s | Medium | Standalone OEM CBMM skid using Modbus RTU/TCP or legacy S7-300/400 |

**Mandatory OT Security Controls (IEC 62443):**
- Physical Dual-NIC separation with `net.ipv4.ip_forward = 0` and no default gateway on `eth0`.
- Host firewall (`ufw`/`nftables`) default-deny inbound on `eth0`; allow outbound read only to whitelisted SCADA/MIS IP + port.
- Read-only credentials (`Browse/Read/Subscribe` only on OPC UA; `SELECT` on dedicated view only on SQL).
- USB mass storage disabled via kernel policy; automatic hardware watchdog reboot on hang.

---

## 4. Onsite Software Stack (Docker Compose on Ubuntu 24.04 LTS)

- **`collector`:** Python 3.12 (`asyncua`, `pymodbus`, `pyodbc`) — reads 10 tags, enforces sanity bounds, detects `Line Idle / CIP` (`cream_flow_kg_hr < 500` or `churn_rpm < 300`), writes 5-second ticks to TimescaleDB.
- **`tsdb`:** TimescaleDB (PostgreSQL 16) on industrial NVMe — 90-day rolling ring buffer (`< 15 GB` footprint).
- **`inference-api`:** FastAPI + NumPy — computes 30-second rolling medians, builds the 15-feature vector, runs `models/moisture_predictor_100pct_data.json` (`< 5 ms`), executes `computeControlPlan()`, pushes live JSON to the OG dashboard / operator screens.
- **`retrain-worker`:** Scheduled weekly/monthly or every 50–100 new lab rows (or drift-triggered if 48h rolling MAE `> ±0.12%`). Runs `src/build_moisture_predictor_100pct.py` and gates promotion on Champion-Challenger CV checks.
- **`monitor`:** Healthcheck + staleness alarm (`> 30s` missing PLC tick displays `"Sensor Feed Stale"` so operators never act on frozen readings).

---

## 5. Hardware Procurement BOM (India INR Estimates, excl. GST)

Tabular tree ensembles run in `< 5 ms` on a standard fanless industrial x86 CPU — **no GPU / Jetson board is needed**.

### Tier 1 — Minimum Viable Pilot (MVP · 1 Edge Server + Existing Display)
| Item | Spec / Model | Qty | Est. Total (INR) |
|---|---|---|---|
| **Fanless Industrial Edge IPC** | **Advantech ARK-1221L** or **UNO-2372G** (Atom/Celeron, 8–16 GB RAM, Dual GbE, DIN-rail, 12–24V DC) | 1 | ₹65,000 |
| **Industrial Storage** | Wide-temp Industrial NVMe SSD (`512 GB`) | 1 | ₹12,000 |
| **24V DC Power + DC-UPS** | **Mean Well NDR-240-24** + **DUPS20** DC-UPS + `2× 12V 7Ah` AGM batteries | 1 set | ₹16,000 |
| **Protocol Gateway (Conditional)** | **Moxa MGate MB3170** (skip if OPC UA / MIS SQL already has all tags) | 1 | ₹33,000 |
| **Industrial Ethernet Switch** | 5-port DIN-rail switch (Moxa EDS-205A / Advantech EKI-2525) | 1 | ₹12,000 |
| **IP65 SS304 Enclosure & Cabling** | SS304 wall box, DIN rails, MCBs, SPD, shielded S/FTP Cat6A | 1 lot | ₹40,000 |
| **MVP Subtotal** | *(₹1,45,000 if Moxa gateway is not needed)* | | **₹1,78,000** |

### Tier 2 — Production Plant-Hardened Setup (Both CBMM Lines · Dedicated Floor Displays)
| Item | Spec / Model | Qty | Est. Total (INR) |
|---|---|---|---|
| **Production Fanless Edge IPC** | **Advantech UNO-148** or **Siemens SIMATIC IPC227G** (Core i3/i5, 16 GB RAM, Dual/Triple GbE, 512 GB NVMe) | 1 | ₹1,25,000 |
| **Floor Operator Touch Displays** | **15" Full-IP65 SS304 Industrial Touch Panel PC** (gloved capacitive touch, 24V DC, mounted beside Line 1 & 2 HMIs) | 2 | ₹1,90,000 |
| **Power, DC-UPS, Switch & Washdown Mounts** | Mean Well SDR-240-24 + DUPS20 + SPD + Managed Switch + SS304 cabinet & swivel arms + shielded conduit cabling | 1 lot | ₹1,55,000 |
| **Production Subtotal** | *(Payback `< 3 weeks` against `₹0.96 Cr/yr` Butter-3 recovery)* | | **₹4,70,000** |

### Tier 3 — Optional Phase 2 Upgrade: Inline Butter Moisture Analyzer
- **Hardware:** Sanitary IP69K inline NIR probe (e.g., **FOSS ProFoss™ 2 Butter** or NDC/KPM inline NIR) at **₹25 – ₹60 Lakhs per line**.
- **Strategy:** Deploy Tier 1/2 software soft-sensor first (zero pipe cutting, zero plant shutdown) to capture immediate ROI; consider inline NIR only in Phase 2 if full closed-loop PLC dosing automation is desired.

---

## 6. Dairy Washdown Specs, Day-1 Audit & 10-Week Rollout

- **Washdown & Mounting:** Keep the Edge IPC inside the dry, air-conditioned **MCC / SCADA Server Room**; any floor-mounted display must be **IP65 SS304 stainless steel** (resistant to hot-water and caustic/acid CIP spray).
- **Day-1 Palanpur Site Audit Checklist:** (1) Confirm Banas III Palanpur vs Sanadar & exact CBMM PLC model; (2) Confirm SCADA platform & OPC UA license; (3) Check which of the 8 CBMM tags already exist in MIS SQL; (4) Obtain exact tag/register map + CIP/recipe bits; (5) Request 1 OT VLAN IP + 1 IT VLAN IP; (6) Confirm cabinet space & 24V/230V power; (7) Confirm CRT fat % entry workflow; (8) Agree on weekly/monthly QA lab moisture export.
- **10-Week Phased Rollout:** Weeks 1–2 Site Audit & PO → Weeks 3–4 Bench Staging & 72h Soak Test → Weeks 5–6 **Shadow Mode** (silent logging vs hourly QA lab, zero operator exposure) → Weeks 7–8 **Operator Advisory Go-Live** (Lines 1 & 2) → Weeks 9–10 First Seasonal Retrain & Handover.

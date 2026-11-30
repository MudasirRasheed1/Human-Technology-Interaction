"""
Movesense connection check: connects, lists what the sensor offers, then tries to read it.

    python diagnose_movesense.py                       # uses the address from your scan
    python diagnose_movesense.py 0C:8C:DC:3B:5B:A6

Wear the strap (wet electrodes) and unpair it from phones/watches and Windows Bluetooth settings first.
"""
import asyncio
import struct
import sys
import time

from bleak import BleakClient, BleakScanner

ADDRESS = sys.argv[1] if len(sys.argv) > 1 else "0C:8C:DC:3B:5B:A6"
HR_SERVICE = "0000180d-0000-1000-8000-00805f9b34fb"
HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"
GSP_SERVICE = "34802252-7185-4d5d-b431-630e7050e8f0"
GSP_WRITE = "34800001-7185-4d5d-b431-630e7050e8f0"
GSP_NOTIFY = "34800002-7185-4d5d-b431-630e7050e8f0"


def step(msg):
    print(f"\n=== {msg}")


async def main():
    step(f"1. Looking for {ADDRESS} (10 s)")
    dev = await BleakScanner.find_device_by_address(ADDRESS, timeout=10)
    if dev is None:
        print("NOT FOUND. Strap asleep (needs skin contact), out of range, or already connected to another app/phone.")
        return
    print(f"found: {dev.name}")

    step("2. Connecting")
    try:
        client = BleakClient(dev, timeout=20)
        await client.connect()
    except Exception as e:
        print(f"CONNECT FAILED: {type(e).__name__}: {e}")
        print("Most common causes: the strap is paired/connected to a phone app or watch, or paired in Windows "
              "Bluetooth settings (remove it there), or Windows Bluetooth needs turning off and on.")
        return
    print("connected")

    try:
        step("3. Services the sensor offers")
        has_hr = has_gsp = False
        for s in client.services:
            tag = ""
            if s.uuid.lower() == HR_SERVICE:
                has_hr, tag = True, "   <-- standard HEART RATE (what sensor_bridge.py uses)"
            if s.uuid.lower() == GSP_SERVICE:
                has_gsp, tag = True, "   <-- Movesense data service (raw ECG etc.)"
            print(f"{s.uuid}  {s.description}{tag}")

        if has_hr:
            step("4. Listening to heart rate for 20 s")
            got = []

            def on_hr(_, data):
                flags, hr = data[0], (int.from_bytes(data[1:3], "little") if data[0] & 1 else data[1])
                got.append(hr)
                print(f"  hr {hr} bpm   raw {bytes(data).hex()}")

            await client.start_notify(HR_MEASUREMENT, on_hr)
            await asyncio.sleep(20)
            await client.stop_notify(HR_MEASUREMENT)
            if not got:
                print("NO DATA: the service is there but nothing came. Strap not touching skin? Wet the electrodes.")
            elif all(h == 0 for h in got):
                print("Only zeros: the strap is connected but not reading a heartbeat. Tighten it and wet the electrodes.")
            else:
                print("WORKING. sensor_bridge.py should work: python sensor_bridge.py --source ble "
                      f"--ble-address {ADDRESS} --dry-run")
        else:
            print("\nThis firmware has NO standard heart-rate service, so sensor_bridge.py cannot read it as-is.")

        if has_gsp:
            step("5. Trying raw ECG through the Movesense data service (10 s)")
            n = [0]

            def on_gsp(_, data):
                if len(data) >= 6 and data[0] == 2:
                    k = (len(data) - 6) // 4
                    s = struct.unpack_from(f"<{k}i", data, 6)
                    n[0] += k
                    if n[0] % 128 < k:
                        print(f"  {n[0]} ECG samples, latest {s[-1]} uV")
                else:
                    print(f"  reply {bytes(data).hex()}")

            await client.start_notify(GSP_NOTIFY, on_gsp)
            await client.write_gatt_char(GSP_WRITE, bytearray([1, 99]) + b"/Meas/ECG/128", response=True)
            await asyncio.sleep(10)
            await client.write_gatt_char(GSP_WRITE, bytearray([2, 99]), response=True)
            await client.stop_notify(GSP_NOTIFY)
            print(f"ECG samples received: {n[0]}" + ("  -> raw ECG WORKS" if n[0] else "  -> none"))
    finally:
        await client.disconnect()
        print("\ndisconnected")


asyncio.run(main())

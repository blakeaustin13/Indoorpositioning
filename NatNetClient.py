"""
Minimal NatNetClient.py for Motive Tracker 3.x / NatNet 4.x rigid-body streaming.

Drop-in use:
1) Rename this file to NatNetClient.py
2) Put it in the same folder as your Crazyflie GUI script
3) In Motive Streaming settings, turn ON only Rigid Bodies. Turn OFF markers/skeletons/devices.

Compatible API with code that uses:
    from NatNetClient import NatNetClient
    client = NatNetClient(server_ip="127.0.0.1")
    client.newFrameListener = callback(frame_number)
    client.rigidBodyListener = callback(rigid_body_id, position, rotation)
    client.run()
    client.shutdown()
"""

import socket
import struct
import threading
import time

NAT_FRAMEOFDATA = 7
DEFAULT_MULTICAST_ADDR = "239.255.42.99"
DEFAULT_DATA_PORT = 1511


class NatNetClient:
    def __init__(self, server_ip="127.0.0.1", multicast_addr=DEFAULT_MULTICAST_ADDR, data_port=DEFAULT_DATA_PORT):
        self.server_ip = server_ip
        self.multicast_addr = multicast_addr
        self.data_port = int(data_port)

        self.newFrameListener = None
        self.rigidBodyListener = None

        self._sock = None
        self._thread = None
        self._running = False

        # Motive Tracker 3.x uses NatNet 4.x bitstream.
        # This is important because rigid body packets do NOT contain the old per-marker rigid-body block.
        self.natnet_major = 4
        self.natnet_minor = 0

    def run(self):
        if self._running:
            return True

        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.settimeout(0.5)

            # Bind to all local interfaces for multicast data.
            self._sock.bind(("", self.data_port))

            # Join multicast group. Try default interface first, then loopback-friendly fallback.
            try:
                mreq = struct.pack("4s4s", socket.inet_aton(self.multicast_addr), socket.inet_aton("0.0.0.0"))
                self._sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            except OSError:
                mreq = struct.pack("4s4s", socket.inet_aton(self.multicast_addr), socket.inet_aton("127.0.0.1"))
                self._sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)

            self._running = True
            self._thread = threading.Thread(target=self._data_thread, daemon=True)
            self._thread.start()
            return True
        except Exception as e:
            print(f"NatNetClient start failed: {e}")
            self.shutdown()
            return False

    def shutdown(self):
        self._running = False
        try:
            if self._sock is not None:
                self._sock.close()
        except Exception:
            pass
        self._sock = None

    def _data_thread(self):
        while self._running:
            try:
                data, _addr = self._sock.recvfrom(65535)
                self._process_packet(data)
            except socket.timeout:
                continue
            except OSError:
                break
            except Exception as e:
                # Keep stream alive even if one packet parse fails.
                print(f"NatNet parse warning: {e}")
                time.sleep(0.01)

    def _process_packet(self, data):
        if len(data) < 4:
            return
        message_id, packet_size = struct.unpack_from("<HH", data, 0)
        if message_id != NAT_FRAMEOFDATA:
            return
        self._unpack_frame_of_data(data, 4, len(data))

    def _read_i32(self, data, offset):
        return struct.unpack_from("<i", data, offset)[0], offset + 4

    def _read_u16(self, data, offset):
        return struct.unpack_from("<H", data, offset)[0], offset + 2

    def _read_f32(self, data, offset):
        return struct.unpack_from("<f", data, offset)[0], offset + 4

    def _read_vec3(self, data, offset):
        x, y, z = struct.unpack_from("<fff", data, offset)
        return (x, y, z), offset + 12

    def _read_quat(self, data, offset):
        qx, qy, qz, qw = struct.unpack_from("<ffff", data, offset)
        return (qx, qy, qz, qw), offset + 16

    def _read_cstr(self, data, offset):
        end = data.find(b"\x00", offset)
        if end < 0:
            return "", len(data)
        try:
            text = data[offset:end].decode("utf-8", errors="replace")
        except Exception:
            text = ""
        return text, end + 1

    def _safe_skip(self, offset, count):
        return offset + count

    def _unpack_frame_of_data(self, data, offset, data_len):
        # Frame number
        frame_number, offset = self._read_i32(data, offset)
        if self.newFrameListener:
            try:
                self.newFrameListener(frame_number)
            except Exception:
                pass

        # Marker sets
        marker_set_count, offset = self._read_i32(data, offset)
        if marker_set_count < 0 or marker_set_count > 10000:
            return
        for _ in range(marker_set_count):
            _name, offset = self._read_cstr(data, offset)
            marker_count, offset = self._read_i32(data, offset)
            if marker_count < 0 or marker_count > 100000:
                return
            offset = self._safe_skip(offset, marker_count * 12)
            if offset > data_len:
                return

        # Unlabeled markers
        unlabeled_count, offset = self._read_i32(data, offset)
        if unlabeled_count < 0 or unlabeled_count > 100000:
            return
        offset = self._safe_skip(offset, unlabeled_count * 12)
        if offset > data_len:
            return

        # Rigid bodies
        rb_count, offset = self._read_i32(data, offset)
        if rb_count < 0 or rb_count > 10000:
            return

        for _ in range(rb_count):
            if offset + 32 > data_len:
                return

            rb_id, offset = self._read_i32(data, offset)
            pos, offset = self._read_vec3(data, offset)
            quat, offset = self._read_quat(data, offset)

            # NatNet 4.x / 3.x: no old rigid-body marker block here.
            # Mean marker error + params/tracking flags follow.
            if offset + 4 <= data_len:
                _mean_error, offset = self._read_f32(data, offset)
            if offset + 2 <= data_len:
                _params, offset = self._read_u16(data, offset)

            if self.rigidBodyListener:
                try:
                    self.rigidBodyListener(int(rb_id), pos, quat)
                except Exception:
                    pass

        # The rest of the frame may contain skeletons, labeled markers, force plates,
        # devices, timecode, timestamp, and flags depending on Motive settings/version.
        # This client does not need them for Crazyflie rigid-body tracking.

"""
Binding a UDP device before its ArrayType is known.

UDP_HTPA(IP=...) builds its HTPA_UDPReader without an ArrayType: the array
type is only read off the device's answer to the bind call. Binding must
therefore work without the reader's TPArray. Checked against a stand-in for
the socket module, so no device or network is needed.
"""
import socket
import types

import pytest

from hspy.drivers.udp import drivers
from hspy.drivers.udp import HTPA_UDPReader, UDP_HTPA

CALL_ANSWER = (b'HTPA series responsed! I am Arraytype 10 MODTYPE 005\r\n'
               b'MAC-ID: 11.22.33.44.55.66 IP: 192.168.240.080 '
               b'DevID: 1234 Emission is 100\r\n')


class _FakeSocket:
    """Answers the call and bind commands; anything else times out."""

    def __init__(self, *args, stream=None):
        self._queue = []
        self._stream = stream      # endless datagram, e.g. a leftover stream
        self.n_recv = 0

    def setsockopt(self, *args): pass
    def bind(self, *args): pass
    def connect(self, *args): pass
    def settimeout(self, *args): pass
    def close(self): pass

    def sendto(self, data, address):
        if data == b'Calling HTPA series devices':
            self._queue.append(CALL_ANSWER)
        elif data == b'Bind HTPA series device':
            self._queue.append(b'HTPA series device bound\r\n')
        return len(data)

    def recv(self, bufsize):
        self.n_recv += 1
        datagram = self._stream or (self._queue.pop(0) if self._queue else None)
        if datagram is None:
            raise socket.timeout()
        # Windows raises WSAEMSGSIZE for a datagram larger than the buffer
        if len(datagram) > bufsize:
            raise OSError(10040, 'datagram larger than the receive buffer')
        return datagram


@pytest.fixture
def fake_socket(monkeypatch):
    fake = types.SimpleNamespace(socket=_FakeSocket, timeout=socket.timeout,
                                 AF_INET=socket.AF_INET,
                                 SOCK_DGRAM=socket.SOCK_DGRAM,
                                 SOL_SOCKET=socket.SOL_SOCKET,
                                 SO_REUSEADDR=socket.SO_REUSEADDR)
    monkeypatch.setattr(drivers, 'socket', fake)
    monkeypatch.setattr(drivers.time, 'sleep', lambda s: None)


def test_bind_by_ip_without_array_type(fake_socket):
    driver = UDP_HTPA(IP='192.168.240.80')
    assert driver.DevID == 1234
    assert driver.ArrayType == 10
    assert driver.tparray is not None


def test_reader_has_no_tparray_before_the_array_type_is_known():
    assert HTPA_UDPReader().tparray is None


def test_draining_without_array_type_is_bounded(monkeypatch):
    """A device that never stops sending must not keep _read_port busy forever."""
    monkeypatch.setattr(drivers.time, 'sleep', lambda s: None)
    sock = _FakeSocket(stream=b'x' * 1401)
    HTPA_UDPReader()._read_port(sock, ('192.168.240.80', 30444))
    assert sock.n_recv < 10_000

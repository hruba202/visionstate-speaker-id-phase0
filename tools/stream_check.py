"""Read a short HTTP audio sample without saving audio or exposing credentials."""
import array
import base64
import http.client
import math
import socket
import sys
import threading
import time
import wave

RATE = 16000
SECONDS = 5
TARGET = SECONDS * RATE * 2


class LimitedBody:
    def __init__(self, response, deadline):
        self.response = response
        self.deadline = deadline
        self.prefix = b""

    def read(self, size):
        first = self.prefix[:size]
        self.prefix = self.prefix[size:]
        pieces = [first]
        left = size - len(first)
        while left > 0 and time.monotonic() < self.deadline:
            block = self.response.read1(min(left, 4096))
            if not block:
                break
            pieces.append(block)
            left -= len(block)
        return b"".join(pieces)


def signal_result(pcm, verified, status):
    if len(pcm) < 2:
        return status or "No audio received. Enable the stream and retry."
    values = array.array("h", pcm[:len(pcm) // 2 * 2])
    if sys.byteorder != "little":
        values.byteswap()
    rms = math.sqrt(sum(x * x for x in values) / len(values))
    peak = max(map(abs, values))
    fmt = ("WAV header verified: 16 kHz, mono, signed 16-bit PCM."
           if verified else "Raw audio interpreted as 16 kHz, mono, signed 16-bit little-endian PCM. Format unverified.")
    level = f"RMS {20 * math.log10(rms / 32768):.1f} dBFS, peak {peak} / 32768." if rms else "RMS digital silence."
    hint = " Check microphone mute and assistant pause, then speak and retry." if peak < 100 else ""
    ending = f" {status}" if status else ""
    return f"Connected. Read {len(values) / RATE:.2f} s of audio. {fmt} {level}{hint}{ending}"


def probe(host, port, user, password):
    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    conn = http.client.HTTPConnection(host, port, timeout=SECONDS)
    deadline = time.monotonic() + SECONDS
    pcm = bytearray()
    verified = False
    note = None
    timer = None
    try:
        conn.request("GET", "/audio.wav", headers={"Authorization": f"Basic {token}"})
        connection_socket = conn.sock

        def interrupt():
            try:
                connection_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = threading.Timer(max(0, deadline - time.monotonic()), interrupt)
        timer.daemon = True
        timer.start()
        with conn.getresponse() as response:
            if response.status in (409, 429, 503):
                return "Stream busy or unavailable. Free the listener slot and retry."
            if response.status in (401, 403):
                return "Authentication failed. Check the stream username and password."
            if response.status in (404, 410):
                return "Stream endpoint unavailable. Enable VisionState streaming and check its port."
            if response.status != 200:
                return f"Stream returned HTTP {response.status}. Check the stream configuration."
            body = LimitedBody(response, deadline)
            prefix = body.read(12)
            if not prefix:
                return "Connected but no audio arrived. Check that the stream is enabled."
            body.prefix = prefix
            if prefix[:4] == b"RIFF":
                with wave.open(body, "rb") as wav:
                    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (RATE, 1, 2, "NONE"):
                        return "Stream WAV format differs from the pilot requirement (16 kHz mono 16-bit PCM)."
                    verified = True
                    while len(pcm) < TARGET and time.monotonic() < deadline:
                        block = wav.readframes(min(800, (TARGET - len(pcm)) // 2))
                        if not block:
                            break
                        pcm.extend(block)
            else:
                content_type = response.getheader("Content-Type", "").partition(";")[0].strip().lower()
                if content_type not in ("application/octet-stream", "audio/pcm", "audio/x-raw"):
                    return "The response is neither a supported WAV nor a declared raw audio stream."
                while len(pcm) < TARGET and time.monotonic() < deadline:
                    block = body.read(min(1600, TARGET - len(pcm)))
                    if not block:
                        break
                    pcm.extend(block)
    except (TimeoutError, http.client.RemoteDisconnected):
        note = "Audio read timed out. Check the device address, port and network."
    except (wave.Error, EOFError):
        return "Invalid or incomplete WAV header. Check the configured stream."
    except (OSError, http.client.HTTPException):
        note = "Could not read the stream. Check the address, network and whether streaming is enabled."
    finally:
        if timer:
            timer.cancel()
        conn.close()
    if not note and len(pcm) < TARGET:
        note = "The check ended before a full five seconds of audio were received."
    return signal_result(pcm, verified, note)

"""
ElectricS01 website scrobbler.

Sends recognized tracks to the user's website account independently of Last.fm.
"""

import base64
from io import BytesIO
import logging
import threading
from typing import Dict, Optional
from urllib.parse import urlsplit

import requests
from PIL import Image

from config_manager import get_config
from music_recognizer import RecognitionResult

logger = logging.getLogger(__name__)


class WebsiteScrobbler:
    """Scrobbles recognized tracks to ElectricS01's website backend."""

    max_artwork_bytes = 15_000
    max_artwork_base64_length = 20_000
    max_artwork_download_bytes = 2_000_000

    def __init__(self):
        config = get_config()
        scrobbling_config = config.get_scrobbling_config()
        website_config = scrobbling_config.get('website', {})

        self.enabled = website_config.get('enabled', True)
        self.api_origin = website_config.get(
            'api_origin', 'https://electrics01.com'
        ).rstrip('/')
        self.timeout = website_config.get('timeout', 10)
        self.session_token = config.get_secret('WEBSITE_SESSION_TOKEN')
        self._event_lock = threading.Lock()
        self._last_track_payload: Optional[Dict[str, object]] = None
        self._paused = False
        self._stopped = False

        if self.enabled and not self.session_token:
            logger.info("Website scrobbling enabled but no session token is configured")

    def is_available(self) -> bool:
        """Check that website scrobbling is enabled and authenticated."""
        return self.enabled and bool(self.api_origin) and bool(self.session_token)

    def test_connection(self) -> bool:
        """Check the website API session without sending a scrobble."""
        if not self.is_available():
            return False

        try:
            response = requests.get(
                f'{self.api_origin}/api/user',
                headers={'Authorization': self.session_token},
                timeout=self.timeout
            )
        except requests.RequestException as exc:
            logger.error(f"Website API connection failed: {exc}")
            return False

        if response.status_code != 200:
            logger.error(
                "Website API authentication failed with "
                f"{response.status_code}: {response.text[:500]}"
            )
            return False

        logger.info("Website API authentication succeeded")
        return True

    def scrobble(self, result: RecognitionResult) -> bool:
        """Send a recognized track to the website."""
        if not self.is_available():
            return False

        artist = self._bounded_field(result.artist, 70, 'artist')
        title = self._bounded_field(result.title, 80, 'track')
        album = self._bounded_field(result.album or 'Unknown Album', 90, 'album')
        if not artist or not title:
            logger.error("Cannot website-scrobble a track without artist and title")
            return False

        duration = result.duration if isinstance(result.duration, int) else 0
        if duration < 0 or duration > 20_000:
            logger.warning("Track duration is outside the website API range; sending 0")
            duration = 0

        payload = {
            'event': 'scrobble',
            'artist': artist,
            'album': album,
            'track': title,
            'duration_seconds': duration,
            'position_seconds': 0
        }
        payload.update(self._get_artwork(result))

        with self._event_lock:
            if not self._post_event(payload):
                return False
            self._last_track_payload = {
                key: value for key, value in payload.items() if key != 'event'
            }
            self._paused = False
            self._stopped = False

        return True

    def pause(self) -> bool:
        """Mark the last recognized track paused on the website."""
        with self._event_lock:
            if (
                not self.is_available()
                or not self._last_track_payload
                or self._paused
                or self._stopped
            ):
                return False

            payload = {'event': 'paused', **self._last_track_payload}
            if not self._post_event(payload):
                return False

            self._paused = True
            return True

    def resume(self) -> bool:
        """Clear the website's paused state when input audio resumes."""
        with self._event_lock:
            if (
                not self.is_available()
                or not self._last_track_payload
                or not (self._paused or self._stopped)
            ):
                return False

            payload = {'event': 'now_playing', **self._last_track_payload}
            if not self._post_event(payload):
                return False

            self._paused = False
            self._stopped = False
            return True

    def stop(self) -> bool:
        """Mark the last recognized track stopped on the website."""
        with self._event_lock:
            if (
                not self.is_available()
                or not self._last_track_payload
                or self._stopped
            ):
                return False

            payload = {'event': 'stopped', **self._last_track_payload}
            if not self._post_event(payload):
                return False

            self._paused = False
            self._stopped = True
            return True

    def _post_event(self, payload: Dict[str, object]) -> bool:
        event = payload['event']
        try:
            response = requests.post(
                f'{self.api_origin}/api/scrobble',
                json=payload,
                headers={'Authorization': self.session_token},
                timeout=self.timeout
            )
        except requests.RequestException as exc:
            logger.error(f"Website {event} request failed: {exc}")
            return False

        if response.status_code == 400:
            logger.error(
                f"Website API returned 400 for {event}: "
                f"{self._response_error_message(response)}"
            )
            return False

        if not 200 <= response.status_code < 300:
            logger.error(
                f"Website API rejected {event} with {response.status_code}: "
                f"{self._response_error_message(response)}"
            )
            return False

        if event == 'scrobble':
            logger.info(
                f"Scrobbled to website: {payload['artist']} - {payload['track']}"
            )
        else:
            logger.info(f"Website playback event sent: {event}")
        return True

    @staticmethod
    def _response_error_message(response) -> str:
        try:
            body = response.json()
        except ValueError:
            body = None

        if isinstance(body, dict):
            for key in ('message', 'error'):
                message = body.get(key)
                if isinstance(message, str) and message.strip():
                    return message.strip()[:500]

        return response.text[:500]

    @staticmethod
    def _bounded_field(value: Optional[str], maximum: int, field: str) -> str:
        text = (value or '').strip()
        if len(text) > maximum:
            logger.warning(
                f"Website {field} exceeds {maximum} characters; truncating"
            )
            return text[:maximum]
        return text

    def _get_artwork(self, result: RecognitionResult) -> Dict[str, str]:
        metadata = result.metadata or {}
        track = metadata.get('track', {}) if isinstance(metadata, dict) else {}
        images = track.get('images', {}) if isinstance(track, dict) else {}
        artwork_url = images.get('coverart') or images.get('coverarthq')
        if not artwork_url:
            return {}

        parsed_url = urlsplit(artwork_url)
        if parsed_url.scheme != 'https' or not parsed_url.netloc:
            logger.warning("Skipping website artwork with an invalid URL")
            return {}

        try:
            with requests.get(
                artwork_url,
                stream=True,
                timeout=self.timeout
            ) as response:
                response.raise_for_status()
                mime_type = response.headers.get('Content-Type', '').split(';', 1)[0]
                if not mime_type.startswith('image/'):
                    logger.warning("Skipping website artwork with a non-image MIME type")
                    return {}

                image_data = bytearray()
                for chunk in response.iter_content(chunk_size=4096):
                    if len(image_data) + len(chunk) > self.max_artwork_download_bytes:
                        logger.info("Skipping website artwork larger than the download limit")
                        return {}
                    image_data.extend(chunk)
        except requests.RequestException as exc:
            logger.warning(f"Could not download website artwork: {exc}")
            return {}

        if not image_data:
            return {}

        if len(image_data) > self.max_artwork_bytes:
            try:
                with Image.open(BytesIO(image_data)) as image:
                    image = image.convert('RGB')
                    for dimension in (400, 256, 192, 128, 96):
                        resized = image.copy()
                        resized.thumbnail(
                            (dimension, dimension),
                            Image.Resampling.LANCZOS
                        )
                        for quality in (80, 70, 60, 50):
                            compressed = BytesIO()
                            resized.save(
                                compressed,
                                format='JPEG',
                                quality=quality,
                                optimize=True
                            )
                            if compressed.tell() <= self.max_artwork_bytes:
                                image_data = compressed.getvalue()
                                mime_type = 'image/jpeg'
                                break
                        else:
                            continue
                        break
                    else:
                        logger.info("Skipping website artwork that cannot fit the API limit")
                        return {}
            except (OSError, ValueError) as exc:
                logger.warning(f"Could not resize website artwork: {exc}")
                return {}

        artwork_base64 = base64.b64encode(image_data).decode('ascii')
        if len(artwork_base64) > self.max_artwork_base64_length:
            logger.info("Skipping website artwork larger than the API limit")
            return {}

        return {
            'artwork_base64': artwork_base64,
            'artwork_mime_type': mime_type
        }

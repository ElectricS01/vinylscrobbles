import base64
from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image

from src.music_recognizer import RecognitionResult
from src.website_scrobbler import WebsiteScrobbler


def _mock_config(session_token='website-token'):
    config = Mock()
    config.get_scrobbling_config.return_value = {
        'website': {
            'enabled': True,
            'api_origin': 'https://electrics01.com',
            'timeout': 10
        }
    }
    config.get_secret.return_value = session_token
    return config


@patch('src.website_scrobbler.get_config')
@patch('src.website_scrobbler.requests.post')
def test_scrobble_uses_website_contract_without_lastfm(mock_post, mock_get_config):
    mock_get_config.return_value = _mock_config()
    mock_post.return_value = Mock(status_code=204)
    scrobbler = WebsiteScrobbler()
    result = RecognitionResult(
        success=True,
        confidence=0.85,
        provider='shazam',
        artist='Test Artist',
        title='Test Track',
        album=None
    )

    assert scrobbler.scrobble(result)

    args, kwargs = mock_post.call_args
    assert args[0] == 'https://electrics01.com/api/scrobble'
    assert kwargs['headers']['Authorization'] == 'website-token'
    assert kwargs['json'] == {
        'event': 'scrobble',
        'artist': 'Test Artist',
        'album': 'Unknown Album',
        'track': 'Test Track',
        'duration_seconds': 0,
        'position_seconds': 0
    }


@patch('src.website_scrobbler.get_config')
@patch('src.website_scrobbler.requests.post')
def test_scrobble_is_skipped_without_a_session_token(mock_post, mock_get_config):
    mock_get_config.return_value = _mock_config(session_token='')
    scrobbler = WebsiteScrobbler()

    result = RecognitionResult(
        success=True,
        confidence=0.85,
        provider='shazam',
        artist='Test Artist',
        title='Test Track'
    )

    assert not scrobbler.scrobble(result)
    mock_post.assert_not_called()


@patch('src.website_scrobbler.get_config')
@patch('src.website_scrobbler.requests.get')
def test_connection_sends_raw_website_token(mock_get, mock_get_config):
    mock_get_config.return_value = _mock_config()
    mock_get.return_value = Mock(status_code=200)
    scrobbler = WebsiteScrobbler()

    assert scrobbler.test_connection()

    args, kwargs = mock_get.call_args
    assert args[0] == 'https://electrics01.com/api/user'
    assert kwargs['headers']['Authorization'] == 'website-token'


@patch('src.website_scrobbler.get_config')
@patch('src.website_scrobbler.requests.get')
def test_scrobble_downloads_bounded_shazam_artwork(mock_get, mock_get_config):
    mock_get_config.return_value = _mock_config()
    image = Image.effect_noise((512, 512), 100).convert('RGB')
    image_bytes = BytesIO()
    image.save(image_bytes, format='PNG')
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=None)
    response.headers = {'Content-Type': 'image/png'}
    response.iter_content.return_value = [image_bytes.getvalue()]
    mock_get.return_value = response
    scrobbler = WebsiteScrobbler()
    result = RecognitionResult(
        success=True,
        confidence=0.85,
        provider='shazam',
        artist='Test Artist',
        title='Test Track',
        metadata={'track': {'images': {'coverart': 'https://images.example/cover.jpg'}}}
    )

    artwork = scrobbler._get_artwork(result)
    encoded_image = base64.b64decode(artwork['artwork_base64'])

    assert len(artwork['artwork_base64']) <= 20_000
    assert artwork['artwork_mime_type'] == 'image/jpeg'
    assert encoded_image.startswith(b'\xff\xd8')


@patch('src.website_scrobbler.get_config')
@patch('src.website_scrobbler.requests.post')
def test_pause_and_resume_send_website_events(mock_post, mock_get_config):
    mock_get_config.return_value = _mock_config()
    mock_post.return_value = Mock(status_code=204)
    scrobbler = WebsiteScrobbler()
    result = RecognitionResult(
        success=True,
        confidence=0.85,
        provider='shazam',
        artist='Test Artist',
        title='Test Track',
        album='Test Album'
    )

    assert scrobbler.scrobble(result)
    assert scrobbler.pause()
    assert not scrobbler.pause()
    assert scrobbler.resume()

    events = [call.kwargs['json']['event'] for call in mock_post.call_args_list]
    assert events == ['scrobble', 'paused', 'now_playing']


@patch('src.website_scrobbler.get_config')
@patch('src.website_scrobbler.requests.post')
def test_400_response_logs_server_message(mock_post, mock_get_config, caplog):
    mock_get_config.return_value = _mock_config()
    response = Mock(status_code=400, text='{"message":"Invalid track data"}')
    response.json.return_value = {'message': 'Invalid track data'}
    mock_post.return_value = response
    scrobbler = WebsiteScrobbler()
    result = RecognitionResult(
        success=True,
        confidence=0.85,
        provider='shazam',
        artist='Test Artist',
        title='Test Track'
    )

    assert not scrobbler.scrobble(result)
    assert 'Website API returned 400 for scrobble: Invalid track data' in caplog.text


@patch('src.website_scrobbler.get_config')
@patch('src.website_scrobbler.requests.post')
def test_stop_sends_stopped_event_once(mock_post, mock_get_config):
    mock_get_config.return_value = _mock_config()
    mock_post.return_value = Mock(status_code=204)
    scrobbler = WebsiteScrobbler()
    result = RecognitionResult(
        success=True,
        confidence=0.85,
        provider='shazam',
        artist='Test Artist',
        title='Test Track'
    )

    assert scrobbler.scrobble(result)
    assert scrobbler.pause()
    assert scrobbler.stop()
    assert not scrobbler.stop()
    assert scrobbler.resume()
    assert not scrobbler.resume()

    events = [call.kwargs['json']['event'] for call in mock_post.call_args_list]
    assert events == ['scrobble', 'paused', 'stopped', 'now_playing']

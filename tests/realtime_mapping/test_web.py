import json
import threading
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import numpy as np
from web_viewer import MapServer

class WebTest(unittest.TestCase):
    def test_snapshot_and_commands(self):
        server = MapServer(('127.0.0.1', 0))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            server.set_snapshot(np.array([[1., 2., 3.]], np.float32), np.array([[1., .5, 0.]], np.float32))
            root = f'http://127.0.0.1:{server.server_port}'
            with urlopen(root + '/points') as response:
                self.assertEqual(len(response.read()), 15)
            pose = np.eye(4); pose[0, 3] = 0.5
            server.set_pose(pose, 42)
            with urlopen(root + '/pose') as response:
                result = json.load(response)
            self.assertEqual(result['sequence_id'], 42)
            self.assertEqual(result['transform'][0][3], 0.5)
            with urlopen(Request(root + '/command/reset', method='POST')) as response:
                self.assertEqual(response.status, 204)
            self.assertEqual(server.commands.get_nowait(), 'reset')
            with urlopen(Request(root + '/command/export-stl', method='POST')) as response:
                self.assertEqual(response.status, 204)
            self.assertEqual(server.commands.get_nowait(), 'export-stl')
            with self.assertRaises(HTTPError):
                urlopen(Request(root + '/command/reset', method='POST', headers={'Origin': 'http://evil.example'}))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

if __name__ == '__main__': unittest.main()

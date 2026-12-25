import unittest

from images.database_images import DatabaseImages
from images.train_images import TrainImages

class TrainTestCase(unittest.TestCase):
    def setUp(self):
        self._images = TrainImages()

    def test_path(self):
        self.assertEqual(
            "C:\\Users\\Даниил\\.cache\\kagglehub\\datasets\\ultralytics\\coco128\\versions\\3\\coco128\\images\\train2017",
            self._images.path)

    def test_right_size(self):
        arr = self._images.arr
        print(len(arr))
        self.assertGreater(len(arr), 100)

class DatabaseTestCase(unittest.TestCase):
    def setUp(self):
        self._images = DatabaseImages()

    def test_path(self):
        self.assertEqual(
            "D:\\Работа\\Компьютерное зрение\\VOCtrainval_11-May-2012\\VOCdevkit\\VOC2012\\JPEGImages",
            self._images.path)

    def test_right_size(self):
        arr = self._images.arr
        print(len(arr))
        self.assertGreater(len(arr), 1000)

if __name__ == '__main__':
    unittest.main()

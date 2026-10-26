import numpy as np
import sklearn
import sklearn.datasets


class ToyDataset(object):
    '''
    A base class for toy datasets, supporting both static and online data generation.
    '''
    def __init__(self, dim: int, data_file: str = None, static_data: np.ndarray = None):
        if data_file is not None:
            self.static_data = np.load(data_file)
        elif static_data is not None:
            self.static_data = static_data
        else:
            self.static_data = None
        self.dim = dim

    def gen_batch(self, batch_size: int) -> np.ndarray:
        '''
        Generate a batch of data.

        Parameters
        ----------
        batch_size : int
            The number of samples to generate
        Raises:
            NotImplementedError
                If the method is not implemented in a subclass.
        >>> Example:
        >>> dataset = ToyDataset(dim=2)
        >>> dataset.gen_batch(5)  # Raises NotImplementedError
        '''
        raise NotImplementedError

    def data_gen(self, batch_size: int, auto_reset: bool):
        '''
        Generate data in batches, either from static data or online generation.
        Args:
            batch_size (int): The number of samples per batch
            auto_reset (bool): Whether to automatically reset the iterator when the end of the dataset is reached
        Yields:
            np.ndarray: A batch of data
        >>> Example:
            >>> dataset = ToyDataset(dim=2)
            >>> for batch in dataset.data_gen(batch_size=5, auto_reset=True):
            >>>     print(batch)
            >>>     break

        '''
        if self.static_data is not None:
            num_obs = self.static_data.shape[0]
            while True:
                for pos in range(0, num_obs, batch_size):
                    if pos + batch_size > num_obs:  # the last mini-batch has fewer samples
                        if auto_reset:  # no need to use this last mini-batch
                            break
                        else:
                            num_samples = num_obs - pos
                    else:
                        num_samples = batch_size
                    yield self.static_data[pos : pos + num_samples, :]
                if not auto_reset:
                    break
                np.random.shuffle(self.static_data)
        else:
            while True:
                yield self.gen_batch(batch_size)


class OnlineToyDataset(ToyDataset):
    '''
    Online version of the ToyDataset that generates data on-the-fly.
    '''
    def __init__(self, data_name: str, discrete_dim: int = 16, inf_train_gen_data: np.ndarray = None):
        super(OnlineToyDataset, self).__init__(2)
        assert discrete_dim % 2 == 0
        self.data_name = data_name
        self.rng = np.random.RandomState()
        self.inf_train_gen_data = inf_train_gen_data

        if self.inf_train_gen_data is None:
            raise ValueError("inf_train_gen_data must be provided for OnlineToyDataset")
        self.f_scale = np.max(np.abs(self.inf_train_gen_data)) + 1   # for normalization
        self.int_scale = 2 ** (discrete_dim / 2 - 1) / (self.f_scale + 1)
        print('f_scale,', self.f_scale, 'int_scale,', self.int_scale)

    def gen_batch(self, inf_train_gen_data: np.ndarray = None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate a batch of data.

        Args:
            batch_size (int): The number of samples in the batch

        Returns:
            np.ndarray: A batch of data
        >>> Example:
            >>> dataset = OnlineToyDataset(data_name="swissroll")
            >>> batch = dataset.gen_batch(batch_size=5)

        '''
        if inf_train_gen_data is not None:
            return inf_train_gen_data
        if self.inf_train_gen_data is not None:
            return self.inf_train_gen_data
        raise ValueError("No data available for generating batch")

    def gen_batch_with_seed(self, inf_train_gen_data: np.ndarray = None, seed: int = 0) -> np.ndarray:
        rng = np.random.RandomState(seed)
        if inf_train_gen_data is not None:
            return inf_train_gen_data
        if self.inf_train_gen_data is not None:
            return self.inf_train_gen_data
        raise ValueError("No data available for generating batch with seed")


# Dataset iterator
class OnlineToyDatasetIterator:
    '''
    Iterator for the OnlineToyDataset.
    Provides methods to iterate over batches of data.
    '''
    def __init__(self, dataset: OnlineToyDataset = None, batch_size: int = 200):
        if dataset is None:
            dataset = OnlineToyDataset(data_name="swissroll", discrete_dim=16, inf_train_gen_data=np.random.randn(1000, 2))
        self.dataset = dataset
        self.batch_size = batch_size

    def __iter__(self):
        '''
        Returns the iterator itself.

        Returns:
            OnlineToyDatasetIterator: The iterator instance
        >>> Example:
        >>> iterator = OnlineToyDatasetIterator(dataset=OnlineToyDataset(data_name="swissroll"))
        >>> next(iterator)
        array([[ 0.123,  0.456],
               [ 0.789,  0.012],
               [ 0.345,  0.678],
               [ 0.901,  0.234],
               [ 0.567,  0.890]], dtype=float32)

        '''
        return self

    def __next__(self):
        '''
        Returns the next batch of data from the dataset.

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> iterator = OnlineToyDatasetIterator(dataset=OnlineToyDataset(data_name="swissroll"))
        >>> next(iterator)
        array([[ 0.123,  0.456],
               [ 0.789,  0.012],
               [ 0.345,  0.678],
               [ 0.901,  0.234],
               [ 0.567,  0.890]], dtype=float32)
        '''
        return self.dataset.gen_batch(batch_size=self.batch_size)

    def next_with_seed(self, seed: int = 0):
        '''
        Returns the next batch of data from the dataset using the specified seed.

        Args:
            seed (int, optional): The seed for the random number generator (default is 0)

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> iterator = OnlineToyDatasetIterator(dataset=OnlineToyDataset(data_name="swissroll"))
        >>> iterator.next_with_seed(seed=1)
        array([[ 0.123,  0.456],
               [ 0.789,  0.012],
               [ 0.345,  0.678],
               [ 0.901,  0.234],
               [ 0.567,  0.890]], dtype=float32)
        '''
        return self.dataset.gen_batch_with_seed(seed=seed, inf_train_gen_data=self.dataset.inf_train_gen_data)
    
    def inf_train_gen_swissroll(data: str="swissroll", rng=None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate an infinite batch of training data for the specified dataset.

        Args:
            data (str): The name of the dataset to generate (default is "swissroll")
            rng (np.random.RandomState, optional): Random number generator (default is None)
            batch_size (int, optional): The number of samples in each batch (default is 200)

        Returns:
            np.ndarray: A batch of data
            >>> Example:
            >>> batch = inf_train_gen_swissroll(data="swissroll", rng=np.random.RandomState(1), batch_size=5)
            >>> print(batch)
            >>> batch.shape
            (5, 2)
        '''
        if rng is None:
            rng = np.random.RandomState()

        if data == "swissroll":
            data = sklearn.datasets.make_swiss_roll(n_samples=batch_size, noise=1.0, random_state=rng)[0]
            data = data.astype("float32")[:, [0, 2]]
            data /= 5
            return data
        else:
            raise NotImplementedError

    def inf_train_gen_circles(data: str="circles", rng=None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate an infinite batch of training data for the circles dataset.

        Args:
            data (str): The name of the dataset to generate (default is "circles")
            rng (np.random.RandomState, optional): Random number generator (default is None)
            batch_size (int, optional): The number of samples in each batch (default is 200)

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> batch = inf_train_gen_circles(data="circles", rng=np.random.RandomState(1), batch_size=5)
        >>> print(batch)
        >>> batch.shape
        (5, 2)
        '''
        if rng is None:
            rng = np.random.RandomState()

        if data == "circles":
            data = sklearn.datasets.make_circles(n_samples=batch_size, factor=.5, noise=0.08, random_state=rng)[0]
            data = data.astype("float32")
            data *= 3
            return data
        else:
            raise NotImplementedError

    def inf_train_gen_moons(data: str="moons", rng: np.random.RandomState = None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate an infinite batch of training data for the moons dataset.

        Args:
            data (str): The name of the dataset to generate (default is "moons")
            rng (np.random.RandomState, optional): Random number generator (default is None)
            batch_size (int, optional): The number of samples in each batch (default is 200)

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> batch = inf_train_gen_moons(data="moons", rng=np.random.RandomState(1), batch_size=5)
        >>> print(batch)
        >>> batch.shape
        (5, 2)
        '''

        if data == "moons":
            data = sklearn.datasets.make_moons(n_samples=batch_size, noise=0.1, random_state=rng)[0]
            data = data.astype("float32")
            data = data * 2 + np.array([-1, -0.2])
            return data
        else:
            raise NotImplementedError

    def inf_train_gen_8gaussians(data: str="8gaussians", rng: np.random.RandomState = None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate an infinite batch of training data for the 8 Gaussians dataset.

        Args:
            data (str): The name of the dataset to generate (default is "8gaussians")
            rng (np.random.RandomState, optional): Random number generator (default is None)
            batch_size (int, optional): The number of samples in each batch (default is 200)

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> batch = inf_train_gen_8gaussians(data="8gaussians", rng=np.random.RandomState(1), batch_size=5)
        >>> print(batch)
        >>> batch.shape
        (5, 2)
        '''
        if rng is None:
            rng = np.random.RandomState()

        if data == "8gaussians":
            scale = 4.
            centers = [(1, 0), (-1, 0), (0, 1), (0, -1), (1. / np.sqrt(2), 1. / np.sqrt(2)),
                    (1. / np.sqrt(2), -1. / np.sqrt(2)), (-1. / np.sqrt(2),
                                                            1. / np.sqrt(2)), (-1. / np.sqrt(2), -1. / np.sqrt(2))]
            centers = [(scale * x, scale * y) for x, y in centers]

            dataset = []
            for i in range(batch_size):
                point = rng.randn(2) * 0.5
                idx = rng.randint(8)
                center = centers[idx]
                point[0] += center[0]
                point[1] += center[1]
                dataset.append(point)
            dataset = np.array(dataset, dtype="float32")
            dataset /= 1.414
            return dataset
        else:
            raise NotImplementedError


    def inf_train_gen_pinwheel(data: str="pinwheel", rng: np.random.RandomState = None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate an infinite batch of training data for the pinwheel dataset.

        Args:
            data (str): The name of the dataset to generate (default is "pinwheel")
            rng (np.random.RandomState, optional): Random number generator (default is None)
            batch_size (int, optional): The number of samples in each batch (default is 200)

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> batch = inf_train_gen_pinwheel(data="pinwheel", rng=np.random.RandomState(1), batch_size=5)
        >>> print(batch)
        >>> batch.shape
        (5, 2)
        '''
        if rng is None:
            rng = np.random.RandomState()

        if data == "pinwheel":
            radial_std = 0.3
            tangential_std = 0.1
            num_classes = 5
            num_per_class = batch_size // 5
            rate = 0.25
            rads = np.linspace(0, 2 * np.pi, num_classes, endpoint=False)

            features = rng.randn(num_classes*num_per_class, 2) \
                * np.array([radial_std, tangential_std])
            features[:, 0] += 1.
            labels = np.repeat(np.arange(num_classes), num_per_class)

            angles = rads[labels] + rate * np.exp(features[:, 0])
            rotations = np.stack([np.cos(angles), -np.sin(angles), np.sin(angles), np.cos(angles)])
            rotations = np.reshape(rotations.T, (-1, 2, 2))

            return 2 * rng.permutation(np.einsum("ti,tij->tj", features, rotations))
        else:
            raise NotImplementedError

    def inf_train_gen_2spirals(data: str="2spirals", rng: np.random.RandomState = None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate an infinite batch of training data for the 2spirals dataset.

        Args:
            data (str): The name of the dataset to generate (default is "2spirals")
            rng (np.random.RandomState, optional): Random number generator (default is None)
            batch_size (int, optional): The number of samples in each batch (default is 200)

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> batch = inf_train_gen_2spirals(data="2spirals", rng=np.random.RandomState(1), batch_size=5)
        >>> print(batch)
        >>> batch.shape
        (5, 2)
        '''
        if rng is None:
            rng = np.random.RandomState()

        if data == "2spirals":
            # n = np.sqrt(np.random.rand(batch_size // 2, 1)) * 540 * (2 * np.pi) / 360
            # d1x = -np.cos(n) * n + np.random.rand(batch_size // 2, 1) * 0.5
            # d1y = np.sin(n) * n + np.random.rand(batch_size // 2, 1) * 0.5
            # x = np.vstack((np.hstack((d1x, d1y)), np.hstack((-d1x, -d1y)))) / 3
            # x += np.random.randn(*x.shape) * 0.1

            n = np.sqrt(rng.rand(batch_size // 2, 1)) * 540 * (2 * np.pi) / 360
            d1x = -np.cos(n) * n + rng.rand(batch_size // 2, 1) * 0.5
            d1y = np.sin(n) * n + rng.rand(batch_size // 2, 1) * 0.5
            x = np.vstack((np.hstack((d1x, d1y)), np.hstack((-d1x, -d1y)))) / 3
            x += rng.randn(*x.shape) * 0.1
            return x
        else:
            raise NotImplementedError

    def inf_train_gen_checkerboard(data: str="checkerboard", rng: np.random.RandomState = None, batch_size: int = 200) -> np.ndarray:
        '''
        Generate an infinite batch of training data for the checkerboard dataset.

        Args:
            data (str): The name of the dataset to generate (default is "checkerboard")
            rng (np.random.RandomState, optional): Random number generator (default is None)
            batch_size (int, optional): The number of samples in each batch (default is 200)

        Returns:
            np.ndarray: A batch of data
        >>> Example:
        >>> batch = inf_train_gen_checkerboard(data="checkerboard", rng=np.random.RandomState(1), batch_size=5)
        >>> print(batch)
        >>> batch.shape
        (5, 2)
        '''
        if rng is None:
            rng = np.random.RandomState()

        if data == "checkerboard":
            # x1 = np.random.rand(batch_size) * 4 - 2
            # x2_ = np.random.rand(batch_size) - np.random.randint(0, 2, batch_size) * 2
            # x2 = x2_ + (np.floor(x1) % 2)

            x1 = rng.rand(batch_size) * 4 - 2
            x2_ = rng.rand(batch_size) - rng.randint(0, 2, batch_size) * 2
            x2 = x2_ + (np.floor(x1) % 2)
            return np.concatenate([x1[:, None], x2[:, None]], 1) * 2

        elif data == "line":
            x = rng.rand(batch_size) * 5 - 2.5
            y = x
            return np.stack((x, y), 1)
        elif data == "cos":
            x = rng.rand(batch_size) * 5 - 2.5
            y = np.sin(x) * 2.5
            stacked_xy = np.stack((x, y), 1)
            return stacked_xy
        else:
            raise NotImplementedError
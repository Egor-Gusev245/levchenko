using System;
using System.IO;
using System.Windows.Forms;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    abstract class Layer
    {
        protected string name_Layer; // Имя слоя (используется для имени файла весов)
        string pathDirWeights; // Путь к папке с файлами весов (memory\)
        string pathFileWeights; // Полный путь к CSV-файлу весов данного слоя
        protected int numofneurons; // Количество нейронов в текущем слое
        protected int numofprevneurons; // Количество нейронов в предыдущем слое (число входов)
        protected const double learningrate = 0.12d; // Скорость обучения (шаг градиентного спуска)
        protected const double momentum = 0.7d; // Коэффициент момента инерции (ускоряет и сглаживает обучение)
        private static readonly Random random = new Random(); // Генератор случайных чисел для инициализации весов
        protected double[,] lastdeltaweights; // Матрица прошлых изменений весов (для метода моментов)
        protected Neuron[] neurons; // Массив нейронов текущего слоя

        // Свойство для передачи входного вектора всем нейронам слоя
        public double[] Data
        {
            set
            {
                for (int i = 0; i < numofneurons; i++) // Проход по каждому нейрону слоя
                {
                    neurons[i].Activator(value); // Вычисление взвешенной суммы и активации нейрона
                }
            }
        }

        // Конструктор базового слоя
        protected Layer(int non, int nopn, NeuronType nt, string nm_Layer)
        {
            numofneurons = non; // Сохраняем число нейронов текущего слоя
            numofprevneurons = nopn; // Сохраняем число входов каждого нейрона
            neurons = new Neuron[non]; // Выделяем массив под нейроны слоя
            name_Layer = nm_Layer; // Сохраняем имя слоя
            pathDirWeights = AppDomain.CurrentDomain.BaseDirectory + "memory\\"; // Папка хранения весов
            pathFileWeights = pathDirWeights + name_Layer + "_memory.csv"; // Путь к файлу весов слоя

            lastdeltaweights = new double[non, nopn + 1]; // Матрица дельт весов (+1 под порог/bias)
            double[,] Weights; // Временная матрица загруженных или сгенерированных весов

            if (File.Exists(pathFileWeights)) // Если файл весов уже существует
                Weights = WeightInitialize(MemoryMode.GET, pathFileWeights); // Считываем веса из файла
            else // Если файла весов еще нет
            {
                Directory.CreateDirectory(pathDirWeights); // Создаем папку memory
                Weights = WeightInitialize(MemoryMode.INIT, pathFileWeights); // Генерируем случайные веса и сохраняем
            }

            // Создаем каждый нейрон и передаем ему его строку весов
            for (int i = 0; i < non; i++)
            {
                double[] tmp_weights = new double[nopn + 1]; // Вектор весов для i-го нейрона
                for (int j = 0; j < nopn + 1; j++)
                {
                    tmp_weights[j] = Weights[i, j]; // Копирование j-го веса
                }
                neurons[i] = new Neuron(tmp_weights, nt); // Создание нейрона с нужным типом активации
            }
        }

        // Чтение, сохранение или случайная инициализация матрицы весов в CSV-файле
        public double[,] WeightInitialize(MemoryMode mm, string path)
        {
            char[] delim = new char[] { ';', ' ' }; // Разделители значений в файле: ';' и пробел
            string tmpStr; // Временная строка для формирования записи
            string[] tmpStrWeights; // Массив строк файла весов
            double[,] weights = new double[numofneurons, numofprevneurons + 1]; // Результирующая матрица весов

            switch (mm)
            {
                case MemoryMode.GET: // Загрузка весов из файла
                    tmpStrWeights = File.ReadAllLines(path); // Считывание всех строк файла весов
                    string[] memory_element; // Массив строковых значений весов одного нейрона
                    for (int i = 0; i < numofneurons; i++)
                    {
                        memory_element = tmpStrWeights[i].Split(delim); // Разбиение строки на отдельные числа
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            // Преобразование строки в double (с учетом возможной запятой)
                            weights[i, j] = double.Parse(memory_element[j].Replace(',', '.'),
                                System.Globalization.CultureInfo.InvariantCulture);
                        }
                    }
                    break;
                case MemoryMode.SET: // Сохранение текущих весов нейронов в файл
                    tmpStrWeights = new string[numofneurons]; // Массив строк для записи

                    if (!Directory.Exists(pathDirWeights)) // Проверка существования папки memory
                    {
                        Directory.CreateDirectory(pathDirWeights); // Создание папки при отсутствии
                    }

                    for (int i = 0; i < numofneurons; i++)
                    {
                        tmpStr = neurons[i].Weights[0].ToString(
                            System.Globalization.CultureInfo.InvariantCulture); // Начинаем строку с веса порога
                        for (int j = 1; j < numofprevneurons + 1; j++)
                        {
                            tmpStr += delim[0] + neurons[i].Weights[j].ToString(
                                System.Globalization.CultureInfo.InvariantCulture); // Добавляем остальные веса через ';'
                        }
                        tmpStrWeights[i] = tmpStr; // Записываем собранную строку нейрона
                    }
                    File.WriteAllLines(path, tmpStrWeights); // Перезапись CSV-файла весов
                    break;
                case MemoryMode.INIT: // Первичная инициализация случайными весами [-1; 1]
                    if (!File.Exists(path))
                    {
                        MessageBox.Show("ВНИМАНИЕ " + name_Layer + "_memory.csv синаптических весов не найден! После кнопки ОК " +
                            "создастся отсутствующий файл",
                             "Внимание", MessageBoxButtons.OK, MessageBoxIcon.Exclamation);
                    }

                    for (int i = 0; i < numofneurons; i++)
                    {
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            weights[i, j] = random.NextDouble() * 2.0 - 1.0; // Случайное число в диапазоне от -1.0 до 1.0
                        }
                    }

                    // Сохранение сгенерированных весов в файл
                    tmpStrWeights = new string[numofneurons]; // Массив строк для записи в CSV
                    for (int i = 0; i < numofneurons; i++)
                    {
                        tmpStr = weights[i, 0].ToString(
                            System.Globalization.CultureInfo.InvariantCulture); // Вес порога
                        for (int j = 1; j < numofprevneurons + 1; j++)
                        {
                            tmpStr += delim[0] + weights[i, j].ToString(
                                System.Globalization.CultureInfo.InvariantCulture); // Остальные веса через ';'
                        }
                        tmpStrWeights[i] = tmpStr; // Сохраняем строку в массив
                    }
                    File.WriteAllLines(path, tmpStrWeights); // Записываем файл на диск
                    break;
            }
            return weights; // Возвращаем матрицу весов
        }

        // Обнуление накопленного момента инерции перед новым запуском обучения
        public void ResetMomentum()
        {
            Array.Clear(lastdeltaweights, 0, lastdeltaweights.Length); // Сброс всех элементов матрицы в 0
        }

        abstract public void Recognize(Network net, Layer nextLayer); // Абстрактный метод прямого прохода

        abstract public double[] BackwardPass(double[] stuff); // Абстрактный метод обратного распространения ошибки
    }
}

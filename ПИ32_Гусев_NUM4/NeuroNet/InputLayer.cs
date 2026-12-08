using System;
using System.Globalization;
using System.IO;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class InputLayer
    {
        private double[,] trainset; // Матрица обучающей выборки (строка: [метка, 15 пикселей])
        private double[,] testset; // Матрица тестовой выборки (строка: [метка, 15 пикселей])
        public double[,] Trainset { get => trainset; } // Свойство только для чтения обучающей выборки
        public double[,] Testset { get => testset; } // Свойство только для чтения тестовой выборки

        // Конструктор входного слоя: загружает выборку из файла в зависимости от режима
        public InputLayer(NetworkMode nm)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory; // Базовая директория приложения
            string[] tmpArrStr; // Массив строк, считанных из файла
            string[] tmpStr; // Массив чисел одной строки после Split

            switch (nm)
            {
                case NetworkMode.Train: // Режим обучения
                    tmpArrStr = File.ReadAllLines(path + "train.txt"); // Считывание всех строк обучающей выборки
                    trainset = new double[tmpArrStr.Length, 16]; // 16 столбцов: 1 метка класса + 15 пикселей

                    for (int i = 0; i < tmpArrStr.Length; i++) // Перебор всех строк файла
                    {
                        tmpStr = tmpArrStr[i].Split(' '); // Разбиение i-й строки по пробелам

                        for (int j = 0; j < 16; j++) // Заполнение всех 16 значений строки
                        {
                            trainset[i, j] = double.Parse(tmpStr[j], CultureInfo.InvariantCulture); // Преобразование текста в double
                        }
                    }
                    break;

                case NetworkMode.Test: // Режим тестирования
                    tmpArrStr = File.ReadAllLines(path + "test.txt"); // Считывание всех строк тестовой выборки
                    testset = new double[tmpArrStr.Length, 16]; // 16 столбцов: 1 метка класса + 15 пикселей

                    for (int i = 0; i < tmpArrStr.Length; i++) // Перебор всех строк файла
                    {
                        tmpStr = tmpArrStr[i].Split(' '); // Разбиение i-й строки по пробелам

                        for (int j = 0; j < 16; j++) // Заполнение всех 16 значений строки
                        {
                            testset[i, j] = double.Parse(tmpStr[j], CultureInfo.InvariantCulture); // Преобразование текста в double
                        }
                    }
                    break;
            }
        }

        // Перемешивание строк выборки алгоритмом Фишера — Йетса
        public void Shuffling_Array_Rows(double[,] arr)
        {
            int rowCount = arr.GetLength(0); // Получаем количество строк в матрице
            Random random = new Random(); // Генератор случайных чисел для перестановки
            for (int i = rowCount - 1; i > 0; i--) // Идём с конца массива к началу
            {
                int j = random.Next(i + 1); // Выбираем случайный индекс от 0 до i включительно
                if (i == j) continue; // Если строка выпала сама на себя — пропускаем
                // Меняем местами i-ю и j-ю строки поэлементно
                for (int k = 0; k < 16; k++)
                {
                    double temp = arr[i, k]; // Классический обмен значений через третью переменную
                    arr[i, k] = arr[j, k];
                    arr[j, k] = temp;
                }
            }
        }
    }
}

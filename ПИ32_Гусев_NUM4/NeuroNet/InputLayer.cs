using System;
using System.Globalization;
using System.IO;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class InputLayer
    {
        
        private double[,] trainset;
        private double[,] testset;
        public double[,] Trainset { get => trainset; }
        public double[,] Testset { get => testset; }
        public InputLayer(NetworkMode nm)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory;
            string[] tmpArrStr;
            string[] tmpStr;

            switch (nm)
            {
                case NetworkMode.Train:
                    tmpArrStr = File.ReadAllLines(path + "train.txt"); //считывание ииз файла обучающей выборки
                    trainset = new double[tmpArrStr.Length, 16]; // 16 столбцов: 1 метка цифры + 15 пикселей

                    for (int i=0; i<tmpArrStr.Length; i++)  // цикл перебора строк обучающей выборки
                    {
                        tmpStr = tmpArrStr[i].Split(' '); // разбиение i-ой строки на массив  отдельных символов

                        for (int j=0; j < 16; j++) //заполнение i-ой строки
                        {
                            trainset[i, j] = double.Parse(tmpStr[j], CultureInfo.InvariantCulture); //строковое значение числа преобразуется в двойное число
                        }
                    }
                    break;

                case NetworkMode.Test:
                    tmpArrStr = File.ReadAllLines(path + "test.txt");
                    testset = new double[tmpArrStr.Length, 16];

                    for (int i = 0; i < tmpArrStr.Length; i++)
                    {
                        tmpStr = tmpArrStr[i].Split(' ');

                        for (int j = 0; j < 16; j++)
                        {
                            testset[i, j] = double.Parse(tmpStr[j], CultureInfo.InvariantCulture);
                        }
                    }
                    break;
            }

        }
        // фишер йетс
        public void Shuffling_Array_Rows(double[,] arr)
        {
            int rowCount = arr.GetLength(0); // Получаем количество строк в матрице
            Random random = new Random();
            for (int i = rowCount - 1; i > 0; i--) // Идём с конца массива к началу
            {
                int j = random.Next(i + 1); // Выбираем случайный индекс от 0 до i включительно
                if (i == j) continue; // Если строка выпала сама на себя — пропускаем
                                      // Меняем местами i-ю и j-ю строки
                for (int k = 0; k < 16; k++)
                {
                    double temp = arr[i, k]; // классический обмен значений через третью переменную
                    arr[i, k] = arr[j, k];
                    arr[j, k] = temp;
                }
            }

        }

    }
}

using System;
using System.Drawing;
using System.IO;
using System.Linq;
using ПИ32_Гусев_NUM4.NeuroNet;
using System.Windows.Forms;

namespace ПИ32_Гусев_NUM4
{
    public partial class FormMain : Form
    {
        private double[] inputPixels; // Массив входных сигналов (15 пикселей сетки 3x5)
        private Network network; // Экземпляр искусственной нейронной сети

        // Конструктор главной формы
        public FormMain()
        {
            InitializeComponent(); // Инициализация элементов интерфейса (из Designer.cs)

            inputPixels = new double[15]; // Выделение памяти под 15 входных пикселей
            network = new Network(); // Создание и инициализация нейросети

            buttonLearn.Click += button_SaveTrainSample_Click; // Привязка сохранения обучающего примера
            buttonTest.Click += button_SaveTestSample_Click; // Привязка сохранения тестового примера
        }

        // Обработчик нажатия на кнопку-пиксель: инвертирует цвет и значение (0 или 1)
        private void Change_button_status(object sender, EventArgs e)
        {
            if (((Button)sender).BackColor == Color.White) // Если пиксель белый (выключен)
            {
                ((Button)sender).BackColor = Color.Black; // Закрашиваем в черный
                inputPixels[((Button)sender).TabIndex] = 1d; // Записываем 1 в массив по TabIndex кнопки
            }
            else // Если пиксель уже черный (включен)
            {
                ((Button)sender).BackColor = Color.White; // Возвращаем белый цвет
                inputPixels[((Button)sender).TabIndex] = 0d; // Записываем 0 в массив
            }
        }

        // Сохранение нарисованного образа в обучающую выборку train.txt
        private void button_SaveTrainSample_Click(object sender, EventArgs e)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory + "train.txt"; // Путь к файлу обучения
            string tmpStr = numericUpDowoutput.Value.ToString(); // Первое число в строке — метка цифры (0–9)

            for (int i = 0; i < inputPixels.Length; i++) // Перебор всех 15 пикселей
            {
                tmpStr += " " + inputPixels[i].ToString(); // Добавление значения пикселя через пробел
            }
            tmpStr += "\n"; // Переход на новую строку

            File.AppendAllText(path, tmpStr); // Дозапись строки в конец файла
        }

        // Сохранение нарисованного образа в тестовую выборку test.txt
        private void button_SaveTestSample_Click(object sender, EventArgs e)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory + "test.txt"; // Путь к файлу тестирования
            string tmpStr = numericUpDowoutput.Value.ToString(); // Первое число — эталонная цифра

            for (int i = 0; i < inputPixels.Length; i++) // Перебор всех 15 пикселей
            {
                tmpStr += " " + inputPixels[i].ToString(); // Добавление значения пикселя через пробел
            }
            tmpStr += "\n"; // Переход на новую строку

            File.AppendAllText(path, tmpStr); // Дозапись строки в конец файла
        }

        // Распознавание текущего нарисованного образа
        private void buttonrecognize_Click(object sender, EventArgs e)
        {
            network.ForwardPass(inputPixels); // Прямой проход сигнала через сеть
            label_output.Text = network.Fact.ToList().IndexOf(network.Fact.Max()).ToString(); // Индекс максимального выхода = распознанная цифра
            label_PROBALITY.Text = (100 * network.Fact.Max()).ToString("0.00") + " %"; // Вероятность (уверенность) сети в процентах
        }

        // Запуск обучения нейросети и вывод графика ошибки
        private void buttonTrain_Click(object sender, EventArgs e)
        {
            network.Train(network); // Обучение сети на выборке train.txt

            for (int i = 0; i < network.E_error_avr.Length; i++) // Перебор ошибок по эпохам
            {
                chart_Eavr.Series[0].Points.AddY(network.E_error_avr[i]); // Добавление точки на график
            }

            MessageBox.Show("Обучение успешно завершенно.", "Информация", MessageBoxButtons.OK, MessageBoxIcon.Information); // Уведомление пользователя
        }

        // Запуск тестирования нейросети и вывод графика ошибки
        private void Test_Click(object sender, EventArgs e)
        {
            network.Test(network); // Прогон сети на тестовой выборке test.txt

            for (int i = 0; i < network.E_error_avr.Length; i++) // Перебор ошибок по эпохам
            {
                chart_Eavr.Series[0].Points.AddY(network.E_error_avr[i]); // Добавление точки на график
            }

            MessageBox.Show("Тестирование успешно завершенно.", "Информация", MessageBoxButtons.OK, MessageBoxIcon.Information); // Уведомление пользователя
        }
    }
}

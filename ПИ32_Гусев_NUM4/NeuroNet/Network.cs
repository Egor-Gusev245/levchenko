using System;

namespace ПИ32_Гусев_NUM4.NeuroNet
{
    class Network
    {
        private InputLayer input_layer = null;
 
        private HiddenLayer hidden_layer1 = new HiddenLayer(70, 15, NeuronType.Hidden, nameof(hidden_layer1));
        private HiddenLayer hidden_layer2 = new HiddenLayer(32, 70, NeuronType.Hidden, nameof(hidden_layer2));
        private OutputLayer output_layer = new OutputLayer(10, 32, NeuronType.Output, nameof(output_layer));
        private double[] fact = new double[10]; // массив фактического выхода сети
        private double[] e_error_avr;
        public double[] Fact { get => fact; }
        public double[] E_error_avr { get => e_error_avr; set => e_error_avr = value; }

        public Network() { }

        public void ForwardPass(double[] netInput)
        {
            hidden_layer1.Data = netInput;
            hidden_layer1.Recognize(null, hidden_layer2);
            hidden_layer2.Recognize(null, output_layer);
            output_layer.Recognize(this, null);
        }

        //непосредественное обучение
        public void Train(Network net)
        {
            input_layer = new InputLayer(NetworkMode.Train);

            int epoches = 6;
            double tmpSumError;
            double[] errors;
            double[] temp_gsums1;
            double[] temp_gsums2;

            e_error_avr = new double[epoches];
            for (int k = 0; k < epoches; k++)
            {
                e_error_avr[k] = 0;
                input_layer.Shuffling_Array_Rows(input_layer.Trainset);
                for (int i = 0; i < input_layer.Trainset.GetLength(0); i++)
                {
                    double[] tmpTrain = new double[15];
                    for (int j = 0; j < tmpTrain.Length; j++)
                        tmpTrain[j] = input_layer.Trainset[i, j + 1]; // пропускаем столбец 0 (метку)

                    ForwardPass(tmpTrain);

                    tmpSumError = 0;
                    errors = new double[fact.Length];
                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == input_layer.Trainset[i, 0]) // One-Hot: для нужной цифры эталон = 1
                            errors[x] = 1.0 - fact[x];
                        else
                            errors[x] = -fact[x]; // 0 - fact

                        tmpSumError += errors[x] * errors[x] / 2; // энергия ошибки
                    }
                    e_error_avr[k] += tmpSumError / errors.Length; //суммарное значение энергии ошибки

                    // корректировка весов (от выхода к входу)
                    temp_gsums2 = output_layer.BackwardPass(errors);
                    temp_gsums1 = hidden_layer2.BackwardPass(temp_gsums2);
                    hidden_layer1.BackwardPass(temp_gsums1);
                }
                e_error_avr[k] /= input_layer.Trainset.GetLength(0); // среднее значение энергии ошибки
            }
            input_layer = null;

            string memoryDir = AppDomain.CurrentDomain.BaseDirectory + @"memory\";
            hidden_layer1.WeightInitialize(MemoryMode.SET, null);
            hidden_layer2.WeightInitialize(MemoryMode.SET, null);
            output_layer.WeightInitialize(MemoryMode.SET, null);
        }

        public void Test(Network net)
        {
            input_layer = new InputLayer(NetworkMode.Test);

            int epoches = 2;
            double tmpSumError;
            double[] errors;

            e_error_avr = new double[epoches];
            for (int k = 0; k < epoches; k++)
            {
                e_error_avr[k] = 0;
                //input_layer.Shuffling_Array_Rows(input_layer.Testset);
                for (int i = 0; i < input_layer.Testset.GetLength(0); i++)
                {
                    double[] tmpTest = new double[15];
                    for (int j = 0; j < tmpTest.Length; j++)
                        tmpTest[j] = input_layer.Testset[i, j + 1];

                    ForwardPass(tmpTest);

                    tmpSumError = 0;
                    errors = new double[fact.Length];
                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == input_layer.Testset[i, 0])
                            errors[x] = 1.0 - fact[x];
                        else
                            errors[x] = -fact[x]; // 0 - fact

                        tmpSumError += errors[x] * errors[x] / 2; // энергия ошибки
                    }
                    e_error_avr[k] += tmpSumError / errors.Length; //суммарное значение энергии ошибки
                }
                e_error_avr[k] /= input_layer.Testset.GetLength(0); // среднее значение энергии ошибки
            }
            input_layer = null;
        }
    }
}

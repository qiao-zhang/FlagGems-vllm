Timeline file description:
1.step_trace.json:You can determine the iteration that takes the longest time based on the iteration length.
	Iteration ID: Iteration ID.
	BP End: BP end time (ns).
	FP_BP Time: FP/BP elapsed time (= BP End – FP Start). The unit is ns.
	Iteration Refresh: Iteration refresh hangover time (= Iteration End – BP End).
	Data_aug Bound: Data augmentation hangover time (= Current FP Start – Previous Iteration End). The elapsed time of iteration 0 is N/A because the previous Iteration End is absent.
	Reduce: Collective communication elapsed time (may involve groups of iterations). If there is only one device, no Reduce data is output.
2.msprof.json:Timeline report.
	1 CPU Layer: Data at the application layer, including the time consumption information of upper-layer application operators. The data needs to be collected only in msproftx or PyTorch scenarios.
	2 CANN Layer: Data at the CANN layer, including the time consumption data of components (such as AscendCL and Runtime) and nodes (operators).
	3 Ascend Hardware Layer: Bottom-layer NPU data, including the time consumption data and iteration trace data of each task stream under Ascend Hardware, Communication and Overlap Analysis communication data, and other system data.
	4 Overlap Analysis Layer: In cluster or multi-device scenarios, computation and communication are sometimes parallel. You can check the pipeline overlapping time (time when computation and communication are parallel) to determine the computation and communication efficiencies.
		Communication Layer: Communication time.
		Communication(Not Overlaopped) Layer: Communication time that is not overlapped.
		Computing: Computation time.
		Free: Interval.

Summary file description:
1.api_statistic.csv:Time spent by AscendCL API, is used to collect statistics on the time spent by API execution at the CANN layer.
	Level: Level of an API, including AscendCL, Runtime, Node, Model, and Communication.

